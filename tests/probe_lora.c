/* Probe: load a LoRA checkpoint and report what the engine parsed. */
#include "h3_lora.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    char error[512] = {0};
    h3_lora *lora = h3_lora_load(argv[1], 1.0f, error, sizeof(error));
    if (!lora) {
        fprintf(stderr, "load failed: %s\n", error);
        return 1;
    }
    printf("adapters  %zu\n", h3_lora_adapter_count(lora));
    printf("tensors   %zu\n", h3_lora_tensor_count(lora));
    printf("skipped   %zu\n", h3_lora_skipped_count(lora));
    printf("ADALN     %s\n", h3_lora_has_module(lora, H3_LORA_MODULE_ADALN) ? "yes" : "no");
    printf("blocks.0  %s\n", h3_lora_has_scope(lora, "blocks.0") ? "yes" : "no");
    printf("final     %s\n", h3_lora_has_scope(lora, "final_layer") ? "yes" : "no");
    printf("alpha     %.3f\n", h3_lora_alpha(lora));
    printf("steps     %d\n", h3_lora_recommended_steps(lora));
    printf("shift     %.3f\n", h3_lora_recommended_shift(lora));
    printf("pdd       %s\n", h3_lora_has_pdd_heads(lora) ? "yes" : "no");
    if (h3_lora_has_pdd_heads(lora)) {
        printf("pdd fine  %d\n", h3_lora_pdd_fine_steps(lora));
        printf("pdd video %dx%d\n", h3_lora_pdd_video_rows(lora),
               h3_lora_pdd_video_columns(lora));
        printf("pdd audio %dx%d\n", h3_lora_pdd_audio_rows(lora),
               h3_lora_pdd_audio_columns(lora));
        int sizes[16], count = 0;
        if (h3_lora_pdd_partition(h3_lora_pdd_fine_steps(lora), 8, sizes,
                                  &count)) {
            printf("pdd 8-way %d blocks of %d\n", count, sizes[0]);
        } else {
            printf("pdd 8-way invalid\n");
        }
    }
    h3_lora_free(lora);
    return 0;
}
