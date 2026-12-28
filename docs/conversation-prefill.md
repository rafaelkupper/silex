# Conversation reuse and Glimmer prefill on RTX 3090

For an 8,192-token chat with an edited assistant reply, Qwen4 reused **8,064 tokens** and Glimmer reused **7,866**. That left 159 and 353 new prompt tokens, respectively. On one card, time to the first token on the follow-up fell from **1,715 to 97 ms** for Qwen4 and from **9,359 to 530 ms** for hybrid Glimmer with caching alone. Faster attention and less draft work brought Glimmer to **250 ms**.

In the [streamed Python edit test](#sampled-python-edits-over-http), time for both requests including generation fell **31% on one GPU and 35% on two** for Qwen4. For Glimmer it fell **61% and 54%**. Every optimized response matched the corresponding stock response byte for byte. Both builds reproduced the same format errors.

On cold 32,768-token prompts, the existing global Tensor Core option reduced single-card prefill from **63.81 s to 35.16 s**. The new local path took it to **25.00 s** and skipping expired draft work to **24.62 s**. On two cards the same sequence was **41.70 s, 25.73 s, 20.65 s and 20.32 s**.

For repeated conversations, start with checkpoint reuse. For long Glimmer prompts, the two attention switches save the most prefill time if the small numerical differences are acceptable. The changes are opt-in. Faster prefill shortens the initial wait. Long answers still spend time decoding. For a one-shot Qwen4 workload the checkpoint costs memory and can add latency. When a Glimmer request already gets a full-history hit, the extra checkpoint may add cost without shortening the next prefill.

[Edited chat](#editing-the-reply) | [Unedited chat](#unedited-replies-and-fresh-launches) | [Python edits](#sampled-python-edits-over-http) | [Cold prefill](#cold-glimmer-prefill) | [Eight turns](#one-growing-conversation) | [Accuracy](#correctness-and-accuracy) | [Reproduce](#reproduce-the-measurements)

## Choose a setting

| Workload | Environment variables to set before launch | What changes |
| --- | --- | --- |
| A Qwen4 chat on slot 0 | `SILEX_PREFIX_CACHE=1` | Keep one exact text prefix with the recurrent state, history, paged attention and draft state. |
| Glimmer with edited replies, retries or reformatted tools | `SILEX_GLIMMER_TURN_CACHE=1` | Keep an earlier checkpoint as well as the existing system and completed history caches. Leave prefix caching enabled. |
| Glimmer with long prompts | `SILEX_GLIMMER_TC_LOCAL_PREFILL=1`, `SILEX_GLIMMER_TC_PREFILL=1` | Use FP16 Tensor Cores for 39 local and 13 global layers. Global attention already had this option. Both paths can change numerical results. |
| Long Glimmer prompts with DFlash-2 | `SILEX_GLIMMER_DF2_PREFILL_SKIP=1` | Skip draft updates outside every required 2,048-token window. The target still reads the whole prompt. |

The new switches default to off. Glimmer retains its existing cache and global-attention defaults. Use `SILEX_PREFIX_CACHE=0` to prevent reuse between requests. Entries live in the daemon and matching tokens can be reused across callers. The cache has no per-user partition. Keep mutually untrusted sessions in separate processes or turn reuse off.

## Editing the reply

The [driver](../tests/bench_conversation.py) puts two random six-digit codes near 80% and 20% of an inspection log. It asks for Cedar, renders the previous answer as `Cedar: 123456` using the actual fixture value, then asks for Quartz. The first sequence contains exactly 8,192 tokens. The edited prompts contain 8,223 tokens for Qwen4 and 8,219 for Glimmer. Silex compares token IDs, so the changed assistant text invalidates the complete history. A valid earlier checkpoint still saves most of the prefill.

The table uses medians of five matched conversations for each setting, seeds 400 through 404. Parentheses give the full range. First and edited columns measure client time to first token (TTFT) in milliseconds. The last column shows the median of the **per-conversation sum** of wall times through the final daemon record, in seconds. It includes generation.

Stock Silex did not report hit counts. The dual-card Glimmer trials ran in batches of one, two and two after guard interruptions on longer jobs. The other rows used five conversations in a single daemon.

| Model, GPUs | Setting | First ms | Edited ms (range) | Reused | Both turns s |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen4, 1 | Stock | 1,715 | 1,715 (1,702 to 1,722) | n/a | 3.49 |
| Qwen4, 1 | Checkpoint | 1,753 | 96.7 (96.5 to 97.3) | 8,064 | 1.89 |
| Qwen4, 2 | Stock | 1,796 | 1,801 (1,796 to 1,806) | n/a | 3.64 |
| Qwen4, 2 | Checkpoint | 1,822 | 84.2 (83.8 to 84.7) | 8,064 | 1.94 |
| Glimmer, 1 | Stock | 9,416 | 9,359 (9,304 to 9,387) | n/a | 18.83 |
| Glimmer, 1 | Checkpoint | 9,421 | 529.6 (526.7 to 532.0) | 7,866 | 10.01 |
| Glimmer, 1 | Combined | 5,310 | 250.2 (247.9 to 250.7) | 7,866 | 5.64 |
| Glimmer, 2 | Stock | 6,826 | 6,741 (6,734 to 6,747) | n/a | 13.64 |
| Glimmer, 2 | Checkpoint | 6,820 | 356.3 (355.9 to 357.4) | 7,866 | 7.24 |
| Glimmer, 2 | Combined | 4,742 | 230.5 (229.9 to 231.0) | 7,866 | 5.04 |

Stock uses `3666dbd`. The checkpoint rows enable reuse with stock attention. Combined adds local and global Tensor Core prefill and draft skipping to the Glimmer checkpoint. The hybrid Glimmer runs use the existing NVFP4 mask 11 with U4S8 MSE. The Qwen4 control and checkpoint both use the UD-IQ4_XS trunk and Q8_0 PLE. Every row uses DFlash-2, temperature zero and an explicit seed.

The Qwen4 checkpoint added 37.5 ms on the first turn on one card and 25.8 ms on two. Across the complete edited conversation it saved 46% and 47% respectively. The combined Glimmer settings cut the two-turn time by 70% and 63%. These savings include the cost of building the checkpoint.

## Unedited replies and fresh launches

The second comparison varies the launch order to check for drift. Each trial starts a fresh daemon, warms it up and runs an edited case and a separate unedited chat. For the final two-card Qwen4 trial, each case had its own warmed launch on both builds after repeated guard interruptions on the stock build.

The unedited case renders the bare six digits from the expected answer. This tests whether the saved history matches what a chat client sends back. With turn reuse enabled, Glimmer now stops the cache update at the first native end-of-turn or end-of-sequence marker. Otherwise, speculative verification can accept more tokens after that marker than the client ever sees. The cache then contains a sequence the client cannot reproduce.

Each row has five trials per case. The edited seeds are 810, 817, 824, 831 and 838. Each unedited seed is one higher.

| Model, GPUs | Setting | Edited ms (range) | Unedited ms (range) | Unedited reused | Unedited both turns s |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen4, 1 | Stock | 1,729 (1,720 to 1,735) | 1,729 (1,721 to 1,734) | n/a | 3.47 |
| Qwen4, 1 | Checkpoint | 96.5 (95.8 to 97.2) | 93.4 (93.0 to 93.8) | 8,064 | 1.89 |
| Qwen4, 2 | Stock | 1,801 (1,799 to 1,804) | 1,799 (1,798 to 1,803) | n/a | 3.61 |
| Qwen4, 2 | Checkpoint | 84.1 (83.4 to 85.8) | 81.7 (80.8 to 82.4) | 8,064 | 1.94 |
| Glimmer, 1 | Stock | 9,299 (9,294 to 9,301) | 9,357 (9,342 to 9,358) | n/a | 18.85 |
| Glimmer, 1 | Checkpoint | 525.9 (524.8 to 533.1) | 70.3 (70.1 to 70.7) | 8,194 | 9.53 |
| Glimmer, 1 | Combined | 249.1 (248.3 to 249.9) | 51.0 (49.8 to 51.6) | 8,194 | 5.43 |
| Glimmer, 2 | Stock | 6,735 (6,704 to 6,738) | 65.1 (64.3 to 6,734) | n/a | 6.96 |
| Glimmer, 2 | Checkpoint | 356.2 (355.4 to 357.0) | 64.6 (64.3 to 66.3) | 8,194 | 6.94 |
| Glimmer, 2 | Combined | 230.8 (229.7 to 233.5) | 47.3 (46.8 to 48.0) | 8,194 | 4.86 |

On one card, unchanged Glimmer replies took 9.34 to 9.36 s with stock Silex and 70.1 to 70.7 ms with the turn checkpoint. On two cards, stock Glimmer took about 65 ms on three unchanged replies and 6.73 s on two. With caching alone the range was 64.3 to 66.3 ms. The similar medians hide those two long waits.

The first reply contained two visible tokens in all ten stock Glimmer trials. All seven slow follow-ups came after a verification step accepted seven draft tokens. In the three fast cases it accepted just one. The new path stops the history at the turn boundary even when the verifier predicts beyond it.

All 20 optimized Glimmer runs reused 8,194 tokens on the unedited follow-up, including the two reply tokens. Qwen4 reused 8,064 with either version of the reply. Stock Glimmer already has a history cache. It does not report hit counts.

## Sampled Python edits over HTTP

**86/100 responses matched the expected Python syntax tree.** The [streaming client](../tests/bench_chat_edits.py) requested two precise edits to the same function in [an existing Python file](../tests/bench_shootout.py). The first changes a time limit. The second keeps that change and adjusts two other constants. The first prompt contained 4,040 tokens for Qwen4 and 3,889 for Glimmer. The follow-ups had 4,269 to 4,270 and 4,102, respectively. Responses used 154 to 174 tokens.

On the second request the client supplied a fixed, reformatted first answer. This isolates the cost of an edit even if the first answers differ. The checks compare the entire parsed function and require a normal stop. They ignore comments and formatting. No generated code ran. This measures a constrained edit to one function, so it cannot estimate general programming ability.

Each row covers five fresh daemon launches with a warm-up. The order of configurations rotates. Times include loopback HTTP and tokenization. First text is the time to the first nonempty content delta on the second request. The last column sums both request times through the final streaming marker. The table gives medians and full ranges. Each setting uses the same prompt IDs for each model and seed.

| Model, GPUs | Setting | Correct | Reused | Second edit, first text ms | Both edits ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen4, 1 | Stock | 6/10 | n/a | 946.9 (944.1 to 955.4) | 2,342.2 (2,333.9 to 2,366.2) |
| Qwen4, 1 | Checkpoint | 6/10 | 3,968 | 162.7 (161.6 to 165.0) | 1,605.9 (1,592.6 to 1,617.6) |
| Qwen4, 2 | Stock | 7/10 | n/a | 979.2 (978.4 to 986.5) | 2,344.0 (2,327.2 to 2,374.8) |
| Qwen4, 2 | Checkpoint | 7/10 | 3,968 | 145.6 (144.8 to 148.4) | 1,533.3 (1,524.3 to 1,564.2) |
| Glimmer, 1 | Stock | 10/10 | n/a | 3,928.4 (3,911.8 to 3,944.6) | 8,172.5 (8,158.1 to 8,191.4) |
| Glimmer, 1 | Checkpoint | 10/10 | 3,766 | 436.1 (433.2 to 438.4) | 4,684.5 (4,672.0 to 4,689.2) |
| Glimmer, 1 | Combined | 10/10 | 3,766 | 251.1 (247.7 to 252.9) | 3,184.6 (3,183.9 to 3,192.3) |
| Glimmer, 2 | Stock | 10/10 | n/a | 2,977.1 (2,972.8 to 2,980.5) | 6,263.7 (6,244.7 to 6,268.5) |
| Glimmer, 2 | Checkpoint | 10/10 | 3,766 | 314.9 (314.2 to 315.6) | 3,604.7 (3,602.4 to 3,610.0) |
| Glimmer, 2 | Combined | 10/10 | 3,766 | 227.8 (226.3 to 228.8) | 2,869.1 (2,868.0 to 2,881.9) |

All 14 failures came from Qwen4. In each case the model wrapped an exact copy of the expected function in Markdown code fences. The prompt explicitly forbade fences. In all 60 comparisons with stock on the same model, seed, turn and GPU layout, the optimized and stock builds returned byte-identical content.

## Cold Glimmer prefill

All cross-request caching is off. Scalar and global-only measurements use the stock binary. The three settings with local Tensor Core attention use the optimized binary.

Each entry is the median of five daemon prefill measurements in milliseconds. The last column shows median input tokens per second, scalar to combined. The settings rotate across the five trials. Each configuration sees the same input for each length and seed. The four lengths start at seed 510 and advance by one. Each new trial adds ten to the starting seed. Some two-card trials ran the 32,768-token input in a separate warmed daemon to reduce sustained load. The seeds and prompt hashes stayed the same. The 513- and 2,183-token inputs exercise partial chunks.

| GPUs | Tokens | Scalar | Existing global | Local only | Both | Both + skip | Tokens/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 513 | 357 | 350 | 334 | 328 | 328 | 1,437 to 1,562 |
| 1 | 2,183 | 1,875 | 1,758 | 1,504 | 1,385 | 1,387 | 1,164 to 1,574 |
| 1 | 8,192 | 9,397 | 7,627 | 7,049 | 5,362 | 5,287 | 872 to 1,549 |
| 1 | 32,768 | 63,812 | 35,161 | 53,165 | 24,997 | 24,618 | 514 to 1,331 |
| 2 | 513 | 316 | 312 | 303 | 300 | 300 | 1,624 to 1,712 |
| 2 | 2,183 | 1,498 | 1,442 | 1,315 | 1,258 | 1,255 | 1,457 to 1,740 |
| 2 | 8,192 | 6,803 | 5,913 | 5,648 | 4,777 | 4,690 | 1,204 to 1,747 |
| 2 | 32,768 | 41,702 | 25,726 | 36,278 | 20,650 | 20,320 | 786 to 1,613 |

The next table separates the gain from the existing global path. The local column divides global-only prefill time by prefill with both paths. The skip column is the median percentage of time saved by adding draft skipping to both paths on the **same seed**. A negative result means the run with skipping took longer.

| GPUs | Tokens | Scalar TTFT ms | Combined TTFT ms | Overall prefill speedup | Adding local | Adding skip |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 513 | 357.4 (357.2 to 359.7) | 329.0 (326.9 to 329.8) | 1.09x | 1.07x | -0.1% |
| 1 | 2,183 | 1,876 (1,873 to 1,878) | 1,388 (1,372 to 1,390) | 1.35x | 1.27x | 0.0% |
| 1 | 8,192 | 9,398 (9,369 to 9,417) | 5,288 (5,261 to 5,313) | 1.78x | 1.42x | +1.3% |
| 1 | 32,768 | 63,813 (63,778 to 63,825) | 24,619 (24,609 to 24,624) | 2.59x | 1.41x | +1.5% |
| 2 | 513 | 316.4 (315.2 to 316.6) | 300.2 (300.0 to 300.9) | 1.05x | 1.04x | +0.1% |
| 2 | 2,183 | 1,499 (1,492 to 1,501) | 1,255 (1,253 to 1,259) | 1.19x | 1.15x | +0.2% |
| 2 | 8,192 | 6,804 (6,767 to 6,817) | 4,691 (4,687 to 4,710) | 1.45x | 1.24x | +1.4% |
| 2 | 32,768 | 41,704 (41,611 to 41,865) | 20,322 (20,317 to 20,366) | 2.05x | 1.25x | +1.6% |

- **1 GPU.** Adding local attention to the global kernel saved a median 28.9% on matched 32,768-token prompts. Draft skipping saved another 1.5% (+1.4% to +1.6%, faster in 5/5 trials).
- **2 GPUs.** Adding local attention to the global kernel saved a median 19.7% on matched 32,768-token prompts. Draft skipping saved another 1.6% (+1.5% to +1.6%, faster in 5/5 trials).

At 513 and 2,183 tokens, no complete 512-token chunk lies outside the final draft window. Differences in those skip columns reflect run-to-run variation. At 32,768 tokens, 30,720 tokens are outside that window with no intermediate checkpoints. This reduces only the work for DFlash-2.

At 32,768 tokens the runs with both attention kernels were faster than every global-only run on the same layout. Adding draft skipping saved another fraction of a second. The time ranges below cover all five runs per setting, in seconds.

| GPUs | Scalar | Existing global | Both | Both + skip |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 63.78 to 63.82 | 35.14 to 35.18 | 24.98 to 25.02 | 24.61 to 24.62 |
| 2 | 41.61 to 41.86 | 25.68 to 25.74 | 20.63 to 20.70 | 20.32 to 20.36 |

## Where Glimmer spends prefill time

A separate build of `b60ac38` recorded CUDA events on the first GPU for every setting, including the scalar and global-only controls. The table shows each stage as a share of elapsed time on that GPU, including any waits for the second card. Each row uses one cold 32,768-token prompt, seed 513, with caching disabled. These diagnostics are excluded from the timing comparisons above.

| GPUs | Setting | Local | Global | QKV + output | MLP | Norm + reduce | Draft | Other |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Scalar | 18.8% | 51.2% | 6.2% | 21.9% | 0.6% | 0.7% | 0.7% |
| 1 | Global only | 32.7% | 14.7% | 10.8% | 38.4% | 1.1% | 1.2% | 1.2% |
| 1 | Both | 5.5% | 20.5% | 15.1% | 53.9% | 1.6% | 1.6% | 1.8% |
| 1 | Both + skip | 5.6% | 20.7% | 15.4% | 54.8% | 1.6% | 0.1% | 1.8% |
| 2 | Scalar | 14.2% | 38.2% | 4.6% | 16.4% | 24.7% | 0.9% | 1.1% |
| 2 | Global only | 21.7% | 8.5% | 7.2% | 25.6% | 34.0% | 1.3% | 1.7% |
| 2 | Both | 3.0% | 10.4% | 8.9% | 31.6% | 42.3% | 1.7% | 2.2% |
| 2 | Both + skip | 3.1% | 10.6% | 9.0% | 32.1% | 43.0% | 0.1% | 2.1% |

Local and global intervals include key and query preparation, KV writes, attention and gating. QKV and output are the attention projections. The norm and reduce column includes residual updates, draft feature capture and the two-card reduction. The last column includes host gaps, transfers, the output head and setup. The intervals cover the first GPU only. Host clocks and process CPU time overlap these intervals.

Skipping reduced the number of prompt tokens sent to the draft projections from 32,768 to 2,048 on both layouts. At 8,192 tokens, a second trace also showed exactly 2,048 draft tokens. The target processed every token. Each 512-token chunk produced 39 local and 13 global attention intervals, and the diagnostic runs matched the uninstrumented token hashes.

With global Tensor Cores enabled and draft skipping off, using the local kernel reduced time in the 39 local layers from 11.47 to 1.38 seconds on one card and 5.58 to 0.62 seconds on two. With all prefill options enabled, the feed-forward layers (MLP) took 13.51 seconds on one card and 6.53 on two.

A second two-card trace timed the cross-card AllReduce separately. At 32,768 tokens it accounted for 8.36 seconds (41.0% of prefill) and the following normalization and residual updates took 0.38 seconds. At 8,192 tokens AllReduce took 2.09 seconds (44.5%). The interval includes waiting for the other card and for work to be submitted. It cannot isolate transfer time. Separating communication from waiting in that interval would be the next step in explaining the two-card cost.

## Full NVFP4

Full NVFP4 uses mask 31, a 32,768-token context and four slots. Its stock single-card setting already uses global Tensor Cores. Its two-card control uses scalar prefill. Compare each row only with the same layout. The memory settings also differ from hybrid Glimmer.

Median times over five matched trials. The edited seeds are 690, 697, 704, 711 and 718. The unedited seeds are one higher. The last column includes both the first request and the edited follow-up. After guard interruptions, the one-card stock pairs starting at 697, 711 and 718 and the two-card stock pair starting at 718 each used a separate warmed process per case.

| GPUs | Setting | First ms | Edited ms (range) | Unedited ms (range) | Both turns s |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Stock | 8,699 | 8,556 (8,529 to 8,563) | 67.4 (66.3 to 68.4) | 17.34 |
| 1 | Combined | 6,367 | 301.6 (300.2 to 304.5) | 57.1 (56.7 to 57.9) | 6.75 |
| 2 | Stock | 7,241 | 7,146 (7,141 to 7,174) | 67.6 (66.8 to 68.6) | 14.46 |
| 2 | Combined | 5,116 | 253.7 (251.8 to 254.2) | 51.2 (50.5 to 52.7) | 5.45 |

## One growing conversation

An eight-turn check started with 4,096 tokens. Each turn added eight inspection records and alternated the requested code. The scripted history inserts three bare answers, two answers with a leading space and two with a label. It always uses the reference digits so that all variants get the same next prompt. The times sum all eight requests including generation. This is one conversation per configuration (seed 975), separate from the five-trial medians.

| Model, GPUs | Setting | Digits only | Final prompt | Reused per follow-up | Evictions | All turns s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4, 1 | Stock | 8/8 | 5,573 | n/a | n/a | 8.28 |
| Qwen4, 1 | Checkpoint | 8/8 | 5,573 | 3,968 to 5,248 | 1 | 2.08 |
| Qwen4, 2 | Stock | 8/8 | 5,573 | n/a | n/a | 8.61 |
| Qwen4, 2 | Checkpoint | 8/8 | 5,573 | 3,968 to 5,248 | 1 | 1.99 |
| Glimmer, 1 | Stock | 7/8 | 5,042 | n/a | n/a | 18.65 |
| Glimmer, 1 | Checkpoint | 7/8 | 5,042 | 4,098 to 4,504 | 10 | 7.10 |
| Glimmer, 1 | Combined | 7/8 | 5,042 | 4,098 to 4,504 | 10 | 4.42 |
| Glimmer, 2 | Stock | 7/8 | 5,042 | n/a | n/a | 5.24 |
| Glimmer, 2 | Checkpoint | 7/8 | 5,042 | 4,098 to 4,504 | 6 | 5.27 |
| Glimmer, 2 | Combined | 7/8 | 5,042 | 4,098 to 4,504 | 6 | 3.96 |

Qwen4 passed all 32 requests. Every Glimmer setting, including stock, returned `Cedar: 618796` instead of the required `618796` on turn seven. All six of those responses failed the digits-only check. The input and output token sequences matched across all settings and layouts for each model.

Every optimized run reused a prefix on all seven follow-ups. Glimmer recovered the full prior prompt plus both answer tokens on turns two and five. Turn eight supplied bare digits in place of the labeled reply. Glimmer fell back to 4,504 tokens, leaving 538 to process. Evictions count replacements since warm-up.

On two cards, the first token on turns two through eight already arrived in 0.14 to 0.50 seconds with stock Glimmer. The extra checkpoint alone took 5.27 seconds for the entire chat against 5.24 seconds on stock. With this one conversation there is no evidence of a time saving from checkpointing alone on that layout.

## Other conversation checks

Single checks at 2,183 tokens used an identical retry, a tool call and result in place of the assistant text, and a changed system message. The table gives tokens restored with the checkpoint settings and stock attention. Each changed system message must miss.

| Model, GPUs | Identical retry | Tool result | Changed system |
| --- | ---: | ---: | ---: |
| Qwen4, 1 | 2,048 | 2,048 | 0 |
| Qwen4, 2 | 2,048 | 2,048 | 0 |
| Glimmer, 1 | 1,722 | 1,722 | 0 |
| Glimmer, 2 | 1,722 | 1,722 | 0 |

With all new options left at their defaults, two more 8,192-token conversations per layout exercised an edit and an unchanged reply. Qwen4 reused zero tokens. Hybrid Glimmer reused only the 186-token system prefix on these inputs. The new features require explicit opt-in.

The [live HTTP suite](../tests/test_conversation_http.py) checked both JSON and server-sent events. On both layouts a 3,430-token Qwen4 edit reused 3,328. Glimmer reused all 3,101 prompt and reply tokens on a faithful replay and 2,753 of 3,126 after an edit. The handler retained the total prompt size, counted fresh tokens separately and omitted missing counts on an early stop. Changing a fact near the beginning of the user message returned the new answer. Changing the system message forced a miss.

Both Glimmer layouts reused 1,190 of the original 1,595 tokens after a client removed the reasoning from a real assistant reply. After reversing the order of the arguments in a generated tool call, both reused 1,484 of 1,886 and used the supplied tool result. These tests keep the original tool definitions and reasoning settings. Changing either can alter the system prefix. A separate set of replay and edit tests also passed on both layouts with tree speculation disabled and with DFlash-2 entirely disabled.

## Memory and draft work

The following measurements cover both turns of the five edited chats. Free memory is the daemon's reading at startup in MiB, before lazy allocations. Peaks are sampled total VRAM use in MiB, including existing allocations and model loading. Short peaks can fall between samples. Two-card values follow GPU order. Accepted/proposed counts are sums. Stock Glimmer can count accepted guesses past the end of a reply. The turn cache stops at the marker. With such short answers these counts help check which draft path ran and cannot establish a change in long-answer throughput. Release is median host time for slot release in milliseconds and can include asynchronous submissions. The paired wall times above also charge waiting on earlier work in the next request.

| Model, GPUs | Setting | Accepted/proposed | Release ms | Evictions | Free MiB | Peak MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4, 1 | Stock | 43/109 | n/a | n/a | 377 | 23,849 |
| Qwen4, 1 | Checkpoint | 43/107 | 0.43 | 5 | 303 | 23,923 |
| Qwen4, 2 | Stock | 42/110 | n/a | n/a | 1,533 / 1,685 | 24,001 / 22,459 |
| Qwen4, 2 | Checkpoint | 42/112 | 0.27 | 5 | 1,491 / 1,653 | 24,001 / 22,491 |
| Glimmer, 1 | Stock | 48/310 | n/a | n/a | 2,515 | 22,977 |
| Glimmer, 1 | Checkpoint | 16/310 | 0.58 | 20 | 2,515 | 22,131 |
| Glimmer, 1 | Combined | 15/333 | 0.56 | 20 | 2,515 | 22,131 |
| Glimmer, 2 | Stock | 28/233 | n/a | n/a | 10,739 / 13,169 | 13,915 / 11,485 |
| Glimmer, 2 | Checkpoint | 13/233 | 1.75 | 8 | 10,739 / 13,169 | 13,953 / 11,485 |
| Glimmer, 2 | Combined | 14/237 | 1.80 | 8 | 10,739 / 13,169 | 14,849 / 11,485 |

Qwen4 keeps one conversation on slot 0. Its checkpoint buffers require about 63.1 MiB on one GPU or 31.7 MiB per rank on two. DFlash-2 adds 10 MiB to the first rank. A hit transfers ownership of whole 128-token pages. Prompts below 321 tokens, images, two-pass loops and other slots bypass the checkpoint. A competing eligible prompt can replace it. An eviction includes replacing a previous conversation. The measured one-card Qwen4 setup had only 303 MiB free at startup with the checkpoint enabled. Check available memory before increasing the context limit or batch size.

Glimmer shares complete pages and copies a partial tail before either copy could be modified. A snapshot can also hold about 78 MiB of local state and 40 MiB of DFlash-2 state across ranks, allocated on demand. An additional checkpoint consumes a cache entry, so the extra eviction traffic matters in a busy server. When memory is tight, serving the request takes priority over preserving the checkpoint.

In a 48-page pool, a 5,888-token Glimmer prompt left room for the partial page and gave a 5,818-token hit. At 6,016 tokens, decode reclaimed the entry. Its next request missed and returned the right answer. Qwen4 retained 5,888 tokens on a 6,016-token retry. The two-card daemon correctly rejected a 6,047-token prompt because it reserves 128 tokens in a 6,144-token context. That rejection preserved the previous checkpoint.

With eight cache entries, Glimmer retained 1,722 tokens from each of two alternating chats. Qwen4 kept a single prefix, so each switch to the other conversation missed. Concurrent hit and miss requests reported different, correct per-request counts. After cancelling a generation, Qwen4 restored zero tokens. Glimmer could still reuse a completed prompt checkpoint without publishing the partial response. Each model then answered an unrelated request correctly.

## Correctness and accuracy

**718 of 724 retrieval responses passed the exact-answer check.** The two-turn and cold-prefill comparisons passed all 644 requests. The eight-turn checks passed 74 of 80. All six failures were the same extra label on turn seven, including both stock Glimmer controls.

In the six-digit retrieval tests, the output token sequences matched across settings on every shared input. The Python edit results above use a separate syntax-based check. Both models require an exact prefix of token IDs. Replay uses the same model, draft state and arithmetic settings as the cold reference. The faster attention kernels change floating-point reduction order, so their accuracy needs a separate comparison.

- **Qwen4.** With fixed short-batch MoE reductions, the new policy matched all 248,320 next-token scores after restore. Both layouts passed the greedy, seeded sampling, truncation and one- and two-token suffix tests with DFlash-2 enabled and disabled. A loaded two-pass adapter bypassed a one-pass checkpoint without destroying it. The normal decoder can vary across identical cold requests. All performance runs kept its normal reductions.
- **Glimmer.** Both layouts matched all 202,048 next-token scores against a cold run with the same switches after a reply edit. A separate 8,192-token fixture reused 7,824 tokens on retry and on edit, matching all 16 generated tokens in each case. Its unchanged continuation reused 8,207. These counts differ from the chat benchmark because the system message changes where the 512-token chunks start.
- **Prefill and decode.** On both layouts, hybrid and full NVFP4 predicted the same next token after prefilling 513 or 2,049 tokens as after prefilling 512 or 2,048 and decoding one token. Each of the four 16-token verification blocks matched serial decoding.
- **Local attention.** The CUDA test filled unused ring positions with non-finite values. All 84 checks passed across both tensor-parallel layouts, including partial chunks, wraparound, nonzero slots and the hybrid format's extra quantization. A separate 40-case probe found eight non-finite outputs with unguarded loads and zero after the fix.
- **Concurrency.** With the new Glimmer switches, four batched requests on one card matched all 68 serial tokens. On two cards, seven of eight sequences matched serial decoding in full, with 126 of 136 tokens equal. Stock and the new build at defaults each matched seven sequences and 121 of 136 tokens. All met the repository threshold. Batch composition can affect generation.

### Numerical comparison with caching or Tensor Cores disabled

The target-only comparison used fixed C++, Python and prose continuations. For Glimmer, the documents were decoded with the Qwen4 tokenizer and re-encoded into 2,318, 2,427 and 2,146 Glimmer tokens respectively. This probe used `c4bd10f` before the later speculative stopping change. It runs with speculation disabled. Each run forced 16 tokens per fixture and compared the entire vocabulary after every forced token. Qwen4 matched every score at all 48 positions per layout with caching on, both from cold and on replay. Another 25 Python prompt lengths near page and kernel boundaries matched at all 100 positions per layout on each pass. Splitting a Qwen4 batch can select a different kernel. The checkpoint policy steps back one page or bypasses a truncated match when that would happen.

Glimmer's table compares with scalar attention on the same hardware. KL is the reference-to-candidate divergence in nats. No attention variant reproduced the whole score vector exactly at any of these positions.

| GPUs | Tensor Core layers | Same top token | Mean KL | Maximum KL |
| ---: | --- | ---: | ---: | ---: |
| 1 | Global | 48/48 | 0.001435 | 0.018954 |
| 1 | Local | 47/48 | 0.001648 | 0.037553 |
| 1 | Both | 48/48 | 0.001538 | 0.025713 |
| 2 | Global | 47/48 | 0.001206 | 0.020245 |
| 2 | Local | 48/48 | 0.001672 | 0.035285 |
| 2 | Both | 48/48 | 0.001188 | 0.012354 |

The short retrieval answers, edits to one Python function and fixed continuations test these specific paths. Broader coding and reasoning quality and long-output decode speed remain outside this comparison.

## Measurement conditions

- The [raw measurements](../benchmarks/conversation_3090_2026-12-27.json) include input and output token hashes, settings, per-request times and per-launch peaks. The reference is `3666dbd`. The optimized retrieval runs used `b60ac38` for Glimmer and `6fc160a` for Qwen4. The sampled edits used `b60ac38` and its matching HTTP server for both optimized models. The Qwen4 inference source is identical on these two revisions. The HTTP checks include the early-stop correction in `117009b`.
- Both RTX 3090s have 24 GiB. Single-card Glimmer used GPU 0 at a 350 W limit, and single-card Qwen4 used GPU 1 at 260 W. Two-card runs used both at those limits. All used CUDA 13.0.3, SM86 release builds, driver 620.85.02 and the same on-device memory protection on GPU 0. Model files were read-only.
- The benchmark ran one daemon at a time. The runner checked both GPUs, kept unrelated resident allocations in place, waited for cooldown, and stopped on new GPU work, changes in power limits, thermal or brake flags, or excessive temperatures. The 175 retrieval and 50 Python editing launches produced 13,440 guard samples. GPU 0 peaked at 64 °C and GPU 1 at 63 °C. Every included timing run had zero change in software thermal, hardware thermal and power brake counters. Across all development probes and timings the guard flagged 34 attempts, which were excluded. The UPS feed had no fresh reading. Instantaneous GPU power samples can exceed the configured limit and do not measure whole-machine power.
- For the retrieval measurements, the client submits token IDs to the daemon and uses a monotonic clock. Startup, tokenization and a 1,024-token warm-up are outside the interval. Each trial requires a successful final record, consistent token counts and a nonempty response. The driver reports an exact answer only if the decoded text matches the expected digits after trimming whitespace. The hashes compare raw token sequences.
- Two-turn time sums the individual request intervals and excludes time spent preparing the next request. The reference emits its completion record before slot release. The new daemon sends it after calling the slot release function. A deferred GPU copy can also affect the next request. The separate HTTP tests cover transport and chat formatting.

## Reproduce the measurements

Build the daemons and tests for SM86 on an RTX 3090. Set `Q` to the Qwen4 model directory, `G` to the Muse-Glimmer trunk and `D` to the corresponding Glimmer DFlash-2 assistant. The Python driver needs the dependencies used by the Silex server and matching tokenizers. Use the same absolute path to each model for every trial. Start with a clean environment for each configuration. Build the reference at `3666dbd` with `make -j4 daemons`. The commands below use the current checkout and its additional test targets.

```sh
make -j4 daemons build/test_qwen_prefix_1gpu build/test_qwen_prefix_2gpu \
  build/test_glimmer_prefill_local_tc build/test_glimmer_verify_suite build/test_glimmer_parity

export SILEX_PREFIX_CACHE=1
python3 tests/bench_conversation.py --arch qwen4 \
  --tokenizer "$Q/pack-Q8_0-trunk40/tokenizer" \
  --case rewrite --lengths 8192 --seed 400 --repeats 5 -- \
  build/silex-1gpu-daemon --gpu-id 1 \
  --trunk "$Q/qwen4-35b-a3b-UD-IQ4_XS-trunk40.gguf" \
  --ple "$Q/Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf" \
  --dflash2 "$Q/dflash2-q4_0-sel4.pack" --max-seq 65536 --max-slots 16 \
  > qwen4-edited.jsonl
```

For two cards use `build/silex-daemon`, omit `--gpu-id` and set `--max-seq 131072`. Unset `SILEX_PREFIX_CACHE` for the Qwen4 control. Leave `SILEX_DETERMINISTIC_MOE` unset for timing.

```sh
export SILEX_GLIMMER_NVFP4=11 SILEX_U4S8_MSE=1
export SILEX_PREFIX_CACHE=1 SILEX_GLIMMER_TURN_CACHE=1
export SILEX_GLIMMER_TC_PREFILL=1 SILEX_GLIMMER_TC_LOCAL_PREFILL=1
export SILEX_GLIMMER_DF2_PREFILL_SKIP=1

python3 tests/bench_conversation.py --arch glimmer --tokenizer "$G" \
  --case rewrite --lengths 8192 --seed 400 --repeats 5 -- \
  build/silex-glimmer-daemon --gpus 1 --gpu-id 0 \
  --trunk "$G" --dflash2 "$D" --max-seq 131072 --max-slots 4 \
  > glimmer-edited.jsonl

export SILEX_PREFIX_CACHE=0 SILEX_GLIMMER_TURN_CACHE=0
python3 tests/bench_conversation.py --arch glimmer --tokenizer "$G" \
  --case cold --lengths 513 2183 8192 32768 --seed 510 --repeats 1 -- \
  build/silex-glimmer-daemon --gpus 1 --gpu-id 0 \
  --trunk "$G" --dflash2 "$D" --max-seq 131072 --max-slots 4 \
  > glimmer-cold.jsonl
```

Use `--gpus 2` without `--gpu-id` and with eight slots on two cards. For the stock hybrid conversation control, keep the hybrid mask and MSE setting and unset all five reuse and prefill variables. For checkpoint-only trials keep the cache variables on and turn the three prefill switches off. For full NVFP4 use mask 31, unset the MSE setting and use a 32,768-token context with four slots on either layout.

Copy [the driver](../tests/bench_conversation.py) to the stock checkout's tests directory and use that checkout's own server and binaries. Run configurations serially, giving each its own output file. The first JSON line records daemon settings. Each subsequent line contains one request, including token hashes, the answer and timing. Compare records by case, length, seed and turn. Check that prompt hashes match before comparing results.

In a combined invocation of `--case rewrite follow`, the second case uses the next seed. To reproduce the cold comparison, keep both cache variables off. Test the stock build with scalar attention and with only the global switch on. Test the new build with local only, both attention switches and both plus draft skipping. Rotate the order each time. Run once for each starting seed in 510, 520, 530, 540 and 550.

Use `--case dialogue --lengths 4096 --seed 975 --repeats 1` for the eight-turn check. The other cases are `follow` for the exact reply, `retry` for the identical first prompt, `tool` for a rendered tool call and result, and `miss` for an edited system message. Each trial starts with a distinct archive number. A prompt from another trial should miss.

### Streamed Python edit comparison

Use the [Python edit driver](../tests/bench_chat_edits.py) with the same daemon commands as above. Keep [the input file](../tests/bench_shootout.py) unchanged. Copy the driver to the stock checkout to test that version. Run from each checkout root, once per seed from 995 through 999, alternating stock and checkpoint settings. Include the combined settings for hybrid Glimmer. Use a separate output file per launch.

```sh
export SILEX_GLIMMER_NVFP4=11 SILEX_U4S8_MSE=1
export SILEX_PREFIX_CACHE=1 SILEX_GLIMMER_TURN_CACHE=1
export SILEX_GLIMMER_TC_PREFILL=1 SILEX_GLIMMER_TC_LOCAL_PREFILL=1
export SILEX_GLIMMER_DF2_PREFILL_SKIP=1
python3 tests/bench_chat_edits.py --tokenizer "$G" --seed 995 -- \
  build/silex-glimmer-daemon --gpus 1 --gpu-id 0 \
  --trunk "$G" --dflash2 "$D" --max-seq 131072 --max-slots 4 \
  > glimmer-edit-995.jsonl
```

The driver runs one short warm-up, then two sampled requests with temperature 0.6, top-p 0.95, min-p 0.05, reasoning off and a 320-token limit. Check the prompt hashes, correctness flags and completion counts.

The separate `sampled_edits` section of the measurement file stores both requests, including the hash of the UTF-8 content. The main `runs` and `counts` cover just the retrieval workload. The `post_run` counts compare response hashes to plain and fenced copies of the exact reference text. The fenced comparison accepts the opening markers for Python, py or an untagged block, a newline on either side of the function, the closing marker and up to two trailing line feeds. This classification leaves the original grade unchanged.

## Correctness checks

```sh
make test-cpu
SILEX_GPU_ID=1 build/test_glimmer_prefill_local_tc
SILEX_PREFIX_CACHE=1 SILEX_GLIMMER_TURN_CACHE=1 \
  SILEX_GLIMMER_TC_PREFILL=1 SILEX_GLIMMER_TC_LOCAL_PREFILL=1 \
  SILEX_GLIMMER_DF2_PREFILL_SKIP=1 SILEX_GLIMMER_NVFP4=11 SILEX_U4S8_MSE=1 \
  build/test_glimmer_verify_suite --model "$G" --dflash2 "$D" \
  --mode prefix --tp 1 --max-seq 32768 --max-slots 4
SILEX_PREFIX_CACHE=1 SILEX_DETERMINISTIC_MOE=1 \
  build/test_qwen_prefix_1gpu --gpu-id 1 \
  --trunk "$Q/qwen4-35b-a3b-UD-IQ4_XS-trunk40.gguf" \
  --ple "$Q/Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf" \
  --dflash2 "$Q/dflash2-q4_0-sel4.pack"
```

To check prefill against a single decode step, run `build/test_glimmer_parity "$G" 1` and `build/test_glimmer_parity "$G" 2` with both Tensor Core options on. Repeat with each quantization setting. The parity test checks next-token agreement at 513 and 2,049 tokens and compares a 16-token verification block with serial decoding.

Use `--tp 2` for the Glimmer two-card check. For Qwen4, switch to `build/test_qwen_prefix_2gpu` and omit `--gpu-id`. A two-pass adapter can be tested with `--loop-adapter`. Omit `--dflash2` for a target-only run. The Glimmer `all` mode also exercises ragged decoding and sampling.

To check the HTTP interface, use the same cache and model settings as the benchmark. The test starts the supplied daemon, binds to loopback on a free port and closes both at completion.

```sh
export SILEX_PREFIX_CACHE=1 SILEX_GLIMMER_TURN_CACHE=1
python3 tests/test_conversation_http.py --tokenizer "$G" -- \
  build/silex-glimmer-daemon --gpus 1 --gpu-id 0 --trunk "$G" \
  --dflash2 "$D" --max-seq 131072 --max-slots 4
```

For Qwen4 use the Qwen4 tokenizer and the complete daemon command from the first example. Run isolated processes with only the variables for that model set.
