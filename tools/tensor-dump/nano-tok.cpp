// nano-tok: tokenize a prompt with the model's tokenizer, print comma-separated ids.
#include "llama.h"
#include <cstdio>
#include <string>
#include <vector>
int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: nano-tok MODEL PROMPT\n"); return 2; }
    llama_backend_init();
    llama_model * m = llama_model_load_from_file(argv[1], llama_model_default_params());
    if (!m) { fprintf(stderr, "load failed\n"); return 1; }
    const llama_vocab * v = llama_model_get_vocab(m);
    std::string p = argv[2];
    std::vector<llama_token> toks(p.size() + 16);
    int n = llama_tokenize(v, p.c_str(), (int) p.size(), toks.data(), (int) toks.size(), true, true);
    if (n < 0) { toks.resize(-n); n = llama_tokenize(v, p.c_str(), (int) p.size(), toks.data(), (int) toks.size(), true, true); }
    for (int i = 0; i < n; i++) printf("%s%lld", i ? "," : "", (long long) toks[i]);
    printf("\n");
    llama_model_free(m);
    llama_backend_free();
    return 0;
}
