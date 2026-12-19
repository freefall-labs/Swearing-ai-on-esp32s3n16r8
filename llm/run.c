/* PC runner for gbot. Not used on the ESP32: everything PC-specific lives here.
 *
 *   run model.bin                      chat: /0 polite, /1 taunts, /2 gaali, /q quit
 *   run model.bin -p "hello" -m 1      one reply
 *   run model.bin --batch < prompts    each input line "<mode><TAB><text>" -> one reply line
 *
 * Options: -m mode (default 2)  -t temperature (default 0.7, 0 = no randomness)
 *          -k top_k (default 12)  -s seed  -v show speed
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "gbot.h"

static void *read_file(const char *path, size_t *size)
{
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *buf = n > 0 ? malloc((size_t)n) : NULL;
    if (buf && fread(buf, 1, (size_t)n, f) != (size_t)n) { free(buf); buf = NULL; }
    fclose(f);
    *size = (size_t)n;
    return buf;
}

static void put(char c, void *user) { (void)user; putchar(c); fflush(stdout); }

static void chomp(char *s)
{
    size_t n = strlen(s);
    while (n && (s[n - 1] == '\n' || s[n - 1] == '\r')) s[--n] = 0;
}

int main(int argc, char **argv)
{
    const char *path = NULL, *prompt = NULL;
    int mode = 2, batch = 0, verbose = 0;
    GbSampler sp = {0.7f, 12, (uint32_t)time(NULL)};
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--batch")) batch = 1;
        else if (!strcmp(a, "-v")) verbose = 1;
        else if (i + 1 < argc && !strcmp(a, "-m")) mode = atoi(argv[++i]);
        else if (i + 1 < argc && !strcmp(a, "-t")) sp.temperature = (float)atof(argv[++i]);
        else if (i + 1 < argc && !strcmp(a, "-k")) sp.top_k = atoi(argv[++i]);
        else if (i + 1 < argc && !strcmp(a, "-s")) sp.rng = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (i + 1 < argc && !strcmp(a, "-p")) prompt = argv[++i];
        else if (!path && a[0] != '-') path = a;
        else { fprintf(stderr, "unknown option %s\n", a); return 2; }
    }
    if (!path) { fprintf(stderr, "usage: run model.bin [-p text] [-m mode] [-t temp] [-k top_k] [-s seed] [--batch] [-v]\n"); return 2; }

    size_t size;
    void *data = read_file(path, &size);
    if (!data) { fprintf(stderr, "can't read %s\n", path); return 1; }
    GbModel m;
    GbState s;
    int err = gb_load(&m, data, size);
    if (err) { fprintf(stderr, "bad model file %s (error %d)\n", path, err); return 1; }
    if (gb_state_init(&s, &m)) { fprintf(stderr, "out of memory\n"); return 1; }
    if (verbose)
        fprintf(stderr, "model: dim %d hidden %d layers %d heads %d vocab %d ctx %d group %d, %zu bytes\n",
                m.dim, m.hidden, m.n_layers, m.n_heads, m.vocab, m.ctx, m.group_size, size);

    char out[512], line[1024];
    if (batch) {
        while (fgets(line, sizeof line, stdin)) {
            chomp(line);
            char *tab = strchr(line, '\t');
            if (!tab) continue;
            *tab = 0;
            gb_reply(&m, &s, &sp, atoi(line), tab + 1, out, sizeof out, NULL, NULL);
            printf("%s\n", out);
        }
    } else if (prompt) {
        clock_t t0 = clock();
        int n = gb_reply(&m, &s, &sp, mode, prompt, out, sizeof out, NULL, NULL);
        printf("%s\n", out);
        if (verbose) {
            double sec = (double)(clock() - t0) / CLOCKS_PER_SEC;
            fprintf(stderr, "%d chars in %.3f s\n", n, sec);
        }
    } else {
        printf("Type to chat. /0 polite, /1 taunts, /2 gaali, /q quit\n");
        for (;;) {
            printf("you: ");
            fflush(stdout);
            if (!fgets(line, sizeof line, stdin)) break;
            chomp(line);
            if (!strcmp(line, "/q")) break;
            if (line[0] == '/' && line[1] >= '0' && line[1] <= '2' && !line[2]) { mode = line[1] - '0'; continue; }
            if (!line[0]) continue;
            printf("bot: ");
            gb_reply(&m, &s, &sp, mode, line, out, sizeof out, put, NULL);
            printf("\n");
        }
    }
    gb_state_free(&s);
    gb_unload(&m);
    free(data);
    return 0;
}
