// Vocabulary-only boundary test. Never initialize a llama context or decode a token.
#include "llama.h"
#include "segment-context.hpp"
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    try {
        const bool lines = argc == 3 && std::string(argv[2]) == "--lines";
        if (argc != 2 && !lines) throw std::runtime_error("expected pinned GGUF path [--lines]");
        auto params = llama_model_default_params();
        params.vocab_only = true;
        params.n_gpu_layers = 0;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(argv[1], params), llama_model_free);
        if (!model) throw std::runtime_error("vocabulary load failed");
        char value[64]{};
        if (llama_model_meta_val_str(model.get(), "nemochonk.context_length", value, sizeof(value)) <= 0)
            throw std::runtime_error("missing Nano context length");
        const int context = std::stoi(value);
        if (context != moenet_native::max_context)
            throw std::runtime_error("unexpected model context limit");
        const auto *vocab = llama_model_get_vocab(model.get());
        std::vector<llama_token> history(context);
        if (lines) {
            // Match the native decoder's single-line tokenization and BOS policy.
            std::string text;
            while (std::getline(std::cin, text)) {
                if (text.empty() || text.size() > moenet_native::max_prompt_bytes)
                    throw std::runtime_error("invalid fixture bytes");
                const int n = llama_tokenize(vocab, text.data(), int(text.size()), history.data(),
                                             int(history.size()), true, text.rfind("[MODEL_SETTINGS]",0)==0);
                if (n <= 0) throw std::runtime_error("fixture exceeds vocabulary window");
                std::cout << n << std::endl;
            }
            return 0;
        }
        auto count = [&](int repeats) {
            if (repeats <= 0 || repeats > moenet_native::max_prompt_bytes / 2)
                throw std::runtime_error("invalid fixture length");
            std::string text(2 * repeats, ' ');
            for (int i = 1; i < int(text.size()); i += 2) text[i] = 'x';
            return llama_tokenize(vocab, text.data(), int(text.size()), history.data(),
                                  int(history.size()), true, false);
        };
        constexpr int cap = 48;
        const int offset = count(16) - 16;
        if (offset < 0 || offset > 2 || count(17) != 17 + offset)
            throw std::runtime_error("unexpected synthetic tokenization");
        std::cout << "{\"context\":" << context << ",\"outputCap\":" << cap
                  << ",\"vocabularySize\":" << llama_vocab_n_tokens(vocab)
                  << ",\"repeatedText\":\" x\",\"addSpecial\":true,\"parseSpecial\":false,\"cases\":[";
        bool first = true;
        for (int expected : {context - cap, context - cap + 1, context}) {
            const int repeats = expected - offset;
            const int n = count(repeats);
            // Mirror the decoder's preflight with the actual GGUF capacity.
            const bool accepted = n > 0 && n <= context - cap;
            if (n != expected || accepted != (expected == context - cap))
                throw std::runtime_error("boundary mismatch");
            std::cout << (first ? "" : ",") << "{\"repeats\":" << repeats
                      << ",\"inputBytes\":" << 2 * repeats << ",\"promptTokens\":" << n
                      << ",\"reservedTotal\":" << n + cap
                      << ",\"budgetAccepted\":" << (accepted ? "true" : "false") << "}";
            first = false;
        }
        std::cout << "]}\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "token-window: " << e.what() << '\n';
        return 1;
    }
}
