// Silex Standalone Zero-Dependency Vision Sidecar for Muse-Glimmer-1.5-30B-NVFP4
// Protocol (compatible with server.py VisionSidecar):
//   Startup prints: READY {"arch":"muse_glimmer_vision","gpu_id":<id>,"lazy":true|false,...}
//   Commands on stdin (line-oriented):
//     ENC <image_path> <sve1_out_path>  ->  OK <n_tokens>  (or ERR <reason>)
//     QUIT                              ->  clean exit
//
// Also supports one-shot CLI mode:
//   silex-glimmer-vision --model <dir> [--gpu-id 0] --encode <img_in> <sve_out>
#include "glimmer_vision.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>

int main(int argc, char** argv) {
    std::string model_dir;
    std::string one_shot_img;
    std::string one_shot_sve;
    int gpu_id = 0;
    int max_tokens = glimmer::GlimmerVisionConfig::kMaxImageTokens;
    bool lazy = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--model") model_dir = next();
        else if (a == "--gpu-id") gpu_id = std::atoi(next().c_str());
        else if (a == "--max-tokens") max_tokens = std::atoi(next().c_str());
        else if (a == "--lazy") lazy = true;
        else if (a == "--encode") {
            one_shot_img = next();
            one_shot_sve = next();
        } else {
            std::fprintf(stderr, "[glimmer-vision] Unknown argument: %s\n", a.c_str());
            return 1;
        }
    }

    if (model_dir.empty()) {
        std::fprintf(stderr,
            "Usage: %s --model <Muse-Glimmer-1.5-30B-NVFP4-dir> [--gpu-id 0] [--max-tokens 4096] [--lazy] "
            "[--encode <img_in> <sve_out>]\n",
            argv[0]);
        return 1;
    }

    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0 || gpu_id < 0 || gpu_id >= n_dev) {
        std::fprintf(stderr, "[glimmer-vision] Invalid CUDA device %d (%d detected)\n", gpu_id, n_dev);
        return 1;
    }

    glimmer::GlimmerVisionEncoder enc;
    std::string err;

    if (!one_shot_img.empty()) {
        if (!enc.load(model_dir, gpu_id, err)) {
            std::fprintf(stderr, "[glimmer-vision] Load failed: %s\n", err.c_str());
            return 1;
        }
        int n_tok = 0;
        const auto t0 = std::chrono::steady_clock::now();
        if (!enc.encode_file_to_sve1(one_shot_img, one_shot_sve, max_tokens, n_tok, err)) {
            std::fprintf(stderr, "[glimmer-vision] Encode failed: %s\n", err.c_str());
            return 1;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("OK %d %.1fms\n", n_tok, ms);
        return 0;
    }

    if (!lazy) {
        if (!enc.load(model_dir, gpu_id, err)) {
            std::printf("ERR %s\n", err.c_str());
            std::fflush(stdout);
            return 1;
        }
    }

    std::printf("READY {\"arch\":\"muse_glimmer_vision\",\"gpu_id\":%d,\"lazy\":%s,\"max_tokens\":%d,\"n_embd\":%d}\n",
                gpu_id, lazy ? "true" : "false", max_tokens, glimmer::GlimmerVisionConfig::kTextHidden);
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string cmd;
        iss >> cmd;
        if (cmd == "QUIT" || cmd == "EXIT") break;
        if (cmd == "ENC") {
            std::string img_p, sve_p;
            iss >> img_p >> sve_p;
            if (img_p.empty() || sve_p.empty()) {
                std::printf("ERR usage: ENC <img_path> <sve_path>\n");
                std::fflush(stdout);
                continue;
            }
            if (!enc.is_loaded()) {
                if (!enc.load(model_dir, gpu_id, err)) {
                    std::printf("ERR load failed: %s\n", err.c_str());
                    std::fflush(stdout);
                    continue;
                }
            }
            int n_tok = 0;
            const auto t0 = std::chrono::steady_clock::now();
            if (!enc.encode_file_to_sve1(img_p, sve_p, max_tokens, n_tok, err)) {
                std::printf("ERR %s\n", err.c_str());
                std::fflush(stdout);
                continue;
            }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "[glimmer-vision] Encoded %s -> %d tokens in %.1f ms\n", img_p.c_str(), n_tok, ms);
            std::printf("OK %d\n", n_tok);
            std::fflush(stdout);
        } else {
            std::printf("ERR unknown command: %s\n", cmd.c_str());
            std::fflush(stdout);
        }
    }

    enc.destroy();
    return 0;
}
