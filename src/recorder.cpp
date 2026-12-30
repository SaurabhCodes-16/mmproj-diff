// Runs llama.cpp's own image preparation and vision encoder on one RGB image and writes the
// result of every named step to disk. It links against llama.cpp unmodified.
//
//   recorder <mmproj.gguf> <image.rgb> <width> <height> <out dir> <tiles> [--flash] [--break NAME]
//
// Prepared pixels are written for every tile, encoder steps only for the first <tiles> of them.
// --flash turns on flash attention, a faster attention path that llama.cpp picks by itself when it can.
// --break changes one setting inside llama.cpp's loaded model. It exists only so the tests can
// check that mmproj-diff blames the right step.

#include "mtmd-image.h"
#include "mtmd-model.h"
#include "mtmd-subcontext.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <vector>

struct writer {
    std::string dir;
    std::ofstream index;
    std::ofstream data; // every result, one after another
    std::set<std::string> seen; // names already used for this tile
    int tile = 0;
    size_t offset = 0; // in floats

    void add(const std::string & name, const std::vector<int64_t> & shape, const float * values, size_t count) {
        data.write((const char *) values, count * sizeof(float));
        index << "{\"tile\":" << tile << ",\"name\":\"" << name << "\",\"offset\":" << offset << ",\"shape\":[";
        for (size_t i = 0; i < shape.size(); i++) {
            index << (i ? "," : "") << shape[i];
        }
        index << "]}\n";
        offset += count;
        if (!data || !index) {
            fprintf(stderr, "cannot write to %s\n", dir.c_str());
            exit(1);
        }
    }
};

// The name to save a result under, or "" to skip it. Only steps mmproj-diff compares are kept: everything else, such
// as attention maps, would take gigabytes. The same step gets the same name in every model.
static std::string step_name(const std::string & name) {
    static const std::set<std::string> steps = {
        "patch_bias", "pos_embed", "layer_inp_normed", "kqv_out", "attn_out", "ffn_inp", "ffn_inp_normed", "ffn_up_b",
        "ffn_out", "layer_out", "norm_b", "pixel_shuffle",
    };
    static const std::map<std::string, std::string> renamed = {
        { "ffn_gelu", "ffn_act" }, { "ffn_gelu_erf", "ffn_act" }, { "ffn_gelu_quick", "ffn_act" }, { "ffn_silu", "ffn_act" },
        { "inp_pos_emb", "pos_embed" }, { "ln1", "layer_inp_normed" },
    };
    const size_t dash = std::min(name.rfind('-'), name.size());
    const std::string base = name.substr(0, dash);
    const auto it = renamed.find(base);
    if (it != renamed.end()) {
        return it->second + name.substr(dash);
    }
    return steps.count(base) ? name : "";
}

// llama.cpp calls this for every node: first to ask if we want it, then with the finished result.
static bool on_tensor(ggml_tensor * t, bool ask, void * user) {
    auto & w = *(writer *) user;
    const std::string name = step_name(t->name);
    const bool wanted = t->type == GGML_TYPE_F32 && !name.empty();
    if (ask) {
        return wanted;
    }
    if (wanted) {
        // Copy row by row, since a view may not be contiguous.
        std::vector<float> out;
        out.reserve(ggml_nelements(t));
        std::vector<uint8_t> raw(ggml_nbytes(t));
        ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
        for (int64_t i3 = 0; i3 < t->ne[3]; i3++)
        for (int64_t i2 = 0; i2 < t->ne[2]; i2++)
        for (int64_t i1 = 0; i1 < t->ne[1]; i1++)
        for (int64_t i0 = 0; i0 < t->ne[0]; i0++) {
            out.push_back(*(const float *) (raw.data() + i3 * t->nb[3] + i2 * t->nb[2] + i1 * t->nb[1] + i0 * t->nb[0]));
        }
        // Qwen3-VL uses the same names again for its deepstack steps, which run after all blocks.
        w.add(w.seen.insert(name).second ? name : "2nd_" + name, { t->ne[0], t->ne[1], t->ne[2], t->ne[3] }, out.data(), out.size());
    }
    return true;
}

int main(int argc, char ** argv) {
    bool flash = false, bad_args = argc < 7;
    std::string fault;
    for (int i = 7; i < argc; i++) {
        const std::string arg = argv[i];
        if (arg == "--flash") {
            flash = true;
        } else if (arg == "--break" && i + 1 < argc) {
            fault = argv[++i];
        } else {
            bad_args = true;
        }
    }
    if (bad_args) {
        fprintf(stderr, "usage: %s <mmproj.gguf> <image.rgb> <width> <height> <out dir> <tiles> [--flash] [--break NAME]\n", argv[0]);
        return 1;
    }
    const int nx = atoi(argv[3]), ny = atoi(argv[4]), n_encode = atoi(argv[6]);
    std::ifstream in(argv[2], std::ios::binary);
    std::vector<uint8_t> rgb((std::istreambuf_iterator<char>(in)), {});
    if (nx <= 0 || ny <= 0 || rgb.size() != (size_t) nx * ny * 3) {
        fprintf(stderr, "image is %zu bytes, expected %d x %d x 3\n", rgb.size(), nx, ny);
        return 1;
    }

    writer w;
    w.dir = argv[5];
    w.index.open(w.dir + "/index.jsonl");
    w.data.open(w.dir + "/data.f32", std::ios::binary);

    try {
        auto models = mtmd_model_load(argv[1], {}, ggml_backend_cpu_buffer_type());
        if (!models.v) {
            fprintf(stderr, "this file has no vision model\n");
            return 1;
        }
        std::unique_ptr<mtmd_image_preprocessor> preprocessor;
        switch (models.v->proj_type) {
            case PROJECTOR_TYPE_IDEFICS3:
                preprocessor = std::make_unique<mtmd_image_preprocessor_idefics3>(models.v.get());
                break;
            case PROJECTOR_TYPE_QWEN3VL:
                preprocessor = std::make_unique<mtmd_image_preprocessor_qwen3vl>(models.v.get());
                break;
            default:
                fprintf(stderr, "only SmolVLM, Idefics3 and Qwen3-VL are supported so far\n");
                return 1;
        }
        auto & hp = models.v->hparams;
        if      (fault == "")            {}
        else if (fault == "resize")      { hp.image_resize_algo = RESIZE_ALGO_BILINEAR; }
        else if (fault == "activation")  { hp.ffn_op = FFN_GELU_QUICK; }
        else if (fault == "norm-eps")    { hp.eps = 0.1f; }
        else {
            fprintf(stderr, "unknown fault '%s'\n", fault.c_str());
            return 1;
        }

        mtmd_image_u8 img;
        img.set_size({ nx, ny }, false);
        img.cpy_buf(rgb);
        auto prep = preprocessor->preprocess(img);
        std::vector<mtmd_image_f32> tiles;
        if (prep.has_overview()) {
            tiles.push_back(std::move(prep.overview));
        }
        for (auto & e : prep.entries) {
            tiles.push_back(std::move(e));
        }

        const int threads = std::clamp((int) std::thread::hardware_concurrency() / 2, 1, 8);
        mtmd_backends backends(nullptr, threads, models.v->max_nodes, on_tensor, &w);
        mtmd_subcontext ctx(*models.v, backends, { flash ? MTMD_FLASH_ATTN_TYPE_ENABLED : MTMD_FLASH_ATTN_TYPE_DISABLED, false });
        for (w.tile = 0; w.tile < (int) tiles.size(); w.tile++) {
            const auto & t = tiles[w.tile];
            w.seen.clear();
            // Stored pixel by pixel (RGBRGB...); Transformers uses one plane per colour.
            const auto & px = t.get_ro_buf();
            const size_t plane = (size_t) t.nx() * t.ny();
            std::vector<float> planes(px.size());
            for (size_t i = 0; i < plane; i++) {
                for (int c = 0; c < 3; c++) {
                    planes[c * plane + i] = px[i * 3 + c];
                }
            }
            w.add("pixels", { t.nx(), t.ny(), 3 }, planes.data(), planes.size());

            if (w.tile >= n_encode) {
                continue;
            }
            const int64_t rows = models.v->n_output_tokens(&t), cols = models.v->n_mmproj_embd();
            std::vector<float> out(rows * cols);
            if (!ctx.encode_image(threads, &t, out)) {
                fprintf(stderr, "encoding failed\n");
                return 1;
            }
            w.add("output", { cols, rows }, out.data(), out.size());
        }
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
