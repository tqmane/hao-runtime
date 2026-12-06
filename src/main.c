/*
 * hao — run an arm64/arm64e Mach-O on x86_64 with native x86_64 libraries.
 *   hao [-v] [--interp] PROGRAM [ARGS...]
 */
#include "hao/runtime.h"
#include "hao/defs.h"
#include "spawn_pref.h"
#include "hao/swiftvalue.h"
#include "hao/identity.h"
#include "hao/native_bundle.h"
#include "hao/bridge.h"
#include "hao/cpufeat.h"
#include "hao/execfd.h"
#include <CommonCrypto/CommonDigest.h>
#include <cpuid.h>
#include <crt_externs.h>
#include <sys/sysctl.h>
#include <errno.h>
#include <libproc.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <mach-o/dyld.h>
#include <fcntl.h>
#include <mach-o/getsect.h>
#include <mach-o/loader.h>
#include <mach/vm_prot.h>
#include <sys/param.h>
#include <sys/mount.h>
#include <sys/proc_info.h>
#include <sys/stat.h>
#include <sys/sysctl.h>

static void usage(void)
{
    fprintf(stderr, "usage: hao [-v|-vv] [--interp] [--stats] [--allow-unsigned] [--arm-app] [--] PROGRAM [ARGS...]\n"
                    "       hao --aot [--check | --mapped-input] [--cache DIR] [--cpu=baseline|host|HEX] [--] [FILE|FOLDER...] | hao --aot --auto\n"
                    "       hao --defs-check [--no-owner-check] FILE | hao --defs-formats\n"
                    "(internal: use `hao run` / `hao aot`)\n");
    exit(64);
}

#include <signal.h>
#include <stdarg.h>
#include <dlfcn.h>
#include <spawn.h>
#include <sys/wait.h>
#include <sys/acl.h>
#include <fts.h>
#include <mach-o/fat.h>
static void watchdog(int sig)
{
    (void)sig;
    hao_thread *t = hao_current_peek();
    if (!t) { fprintf(stderr, "hao: watchdog: (no guest thread)\n"); _exit(124); }
    hao_cpu *c = &t->cpu;
    hao_image *im = hao_image_for_code(c->pc);
    fprintf(stderr, "hao: watchdog: guest pc=%#llx", (unsigned long long)c->pc);
    if (im) fprintf(stderr, " (file vmaddr %#llx)", (unsigned long long)(c->pc - im->slide));
    else { Dl_info di; if (dladdr((void *)(uintptr_t)c->pc, &di) && di.dli_sname) fprintf(stderr, " (native %s)", di.dli_sname); }
    fprintf(stderr, " lr=%#llx", (unsigned long long)c->x[30]);
    if (im) fprintf(stderr, " (file vmaddr %#llx)", (unsigned long long)(c->x[30] - im->slide));
    fprintf(stderr, "\n");
    for (int k = 0; k < 31; k += 4)
        fprintf(stderr, "  x%-2d %016llx x%-2d %016llx x%-2d %016llx x%-2d %016llx\n", k, (unsigned long long)c->x[k], k + 1,
                (unsigned long long)c->x[k + 1], k + 2, (unsigned long long)c->x[k + 2], k + 3, (unsigned long long)c->x[k + 3]);
    _exit(124);
}
static void print_stats(void)
{
    hao_thread *t = hao_current();
    fprintf(stderr, "hao: blocks=%llu steps=%llu native_calls=%llu callbacks=%llu traps=%llu\n",
            (unsigned long long)t->blocks, (unsigned long long)t->steps, (unsigned long long)t->native_calls,
            (unsigned long long)t->callbacks, (unsigned long long)t->traps);
    fprintf(stderr, "hao: threads live=%llu freed=%llu\n", (unsigned long long)hao_threads_live,
            (unsigned long long)hao_threads_freed);
    if (hao_use_jit) hao_jit_stats();
    hao_blocks_stats();
    hao_fnslots_stats();
    hao_swiftmeta_stats();
    hao_callbacks_stats();
    hao_signals_stats();
    hao_code_stats();
    if (!hao_opt.bridge_stats) hao_bridge_stats();   /* with it, the atexit report prints this */
}

/*
 * Per-image guest initialisation (dyld's job for native images), the same
 * steps for the main executable and for guest dylibs. hao_run_initializers
 * (runtime.c) calls it once per image after every image is bound,
 * dependencies first: TLV, Swift, ObjC, global blocks, function-pointer
 * slots, the AOT cache, then the initializers. Every initializer gets the program's argc, argv, envp,
 * apple and ProgramVars, as from dyld.
 */
static int g_argc; static char **g_argv, **g_envp; static const char *g_apple[2];
static struct { uint64_t mh, argc, argv, envp, progname; } g_progvars;
extern bool hao_ids_prepare(hao_image *img);
extern void hao_objc_image_ready(const struct mach_header *);
void hao_guest_image_init(hao_image *img)
{
    bool prepared = hao_ids_prepare(img);
    if (!img->objc_prepared_early) hao_tlv_setup(img);
    /* Swift records first: ObjC registration runs the metadata
     * initializers of Swift classes laid out at run time (objc.c), which
     * may look up this image's types and conformances. */
    extern void hao_swift_register_image(hao_image *);
    hao_swiftmeta_image(img);   /* relative pointers to guest functions -> island thunks, before the runtime reads them */
    hao_swmd_graph_start(img); /* publish guest-dependent records before Swift can construct these keys */
    hao_swift_register_image(img);
    hao_swift_witness_setup();   /* the Optional witnesses guest calls are recognized by (swiftvalue.c) */
    if (!img->objc_prepared_early) {
        hao_objc_read_image(img);
        hao_blocks_register_image(img);
        hao_fnslots_image(img);
    }
    hao_objc_image_ready((const struct mach_header *)(uintptr_t)img->base);
    hao_objc_run_loads(img);
    /* HAO_DIAG_TIME: "registered NAME" covers the steps above and the previous image's initializers */
    char what[160];
    const char *base = strrchr(img->path, '/') ? strrchr(img->path, '/') + 1 : img->path;
    if (hao_opt.diag_time) { snprintf(what, sizeof what, "registered %s", base); hao_phase(what); }
    if (hao_use_jit) {
        if (!prepared) hao_aot_load(img);
        if (hao_opt.diag_time) { snprintf(what, sizeof what, "aot %s", base); hao_phase(what); }
    }
    hao_aot_use_image(img);   /* HAO_AOT_USE: which images run, and whether a cache served them */
    /* every adaptation is made: constant data becomes read-only, as dyld leaves it for initializers */
    if (!hao_image_seal(img)) {   /* fail closed: no initializer runs over writable constant data */
        HAO_LOG(0, "%s: constant data cannot be made read-only; stopping\n", base);
        fflush(HAO_DIAG);
        abort();
    }
    hao_thread *t = hao_current();
    g_progvars.mh = hao_main_image ? hao_main_image->base : img->base;
    g_progvars.argc = (uint64_t)(uintptr_t)_NSGetArgc();
    g_progvars.argv = (uint64_t)(uintptr_t)_NSGetArgv();
    g_progvars.envp = (uint64_t)(uintptr_t)_NSGetEnviron();
    g_progvars.progname = (uint64_t)(uintptr_t)_NSGetProgname();
    uint64_t args[5] = {(uint64_t)g_argc, (uint64_t)(uintptr_t)g_argv, (uint64_t)(uintptr_t)g_envp,
                        (uint64_t)(uintptr_t)g_apple, (uint64_t)(uintptr_t)&g_progvars};
    for (uint64_t k = 0; k < img->init_ptrs_count; k++)
        hao_call_guest(t, ((uint64_t *)(uintptr_t)img->init_ptrs)[k], args, 5);
    for (uint64_t k = 0; k < img->init_offs_count; k++)
        hao_call_guest(t, img->base + ((uint32_t *)(uintptr_t)img->init_offs)[k], args, 5);
}

/* Native ObjC tagged pointers use bit 0 on x86_64 but bit 63 on arm64.
 * Without obfuscation x86 tagged pointers keep bit 63 clear, so translated
 * code treats them as opaque objects and hands them back to native code.
 * libobjc reads this before any code of ours runs: the exec that starts a
 * hao process must pass it. Translated parents pass it to every hao stub
 * they exec (src/process_identity.c); otherwise the stub re-execs itself
 * (hao_self_main), and the CLI's first stage sets it for the second. The
 * guest never sees it in its environment, as natively. */
#define HAO_TAG_ENV "OBJC_DISABLE_TAG_OBFUSCATION"

/* 1: libobjc's obfuscator is zero (the exec passed the switch and libobjc
 * took it); 0: tagged pointers are obfuscated; -1: no libobjc here. */
static int plain_tags(void)
{
    const uintptr_t *obf = (const uintptr_t *)dlsym(RTLD_DEFAULT, "objc_debug_taggedpointer_obfuscator");
    return obf ? *obf == 0 : -1;
}

static int oslog_is_guest(const void *p) { return hao_image_for_addr((uint64_t)(uintptr_t)p) != NULL; }
/* [p, p+n) inside one segment of a guest image that its load commands map without write access
 * (__TEXT; a shared-cache image's read-only segments): what dyld calls immutable for its own images */
static int oslog_immutable(const void *p, size_t n)
{
    uint64_t a = (uint64_t)(uintptr_t)p;
    hao_image *im = hao_image_for_addr(a);
    if (!im || a + n < a) return 0;
    const struct mach_header_64 *mh = (const struct mach_header_64 *)(uintptr_t)im->base;
    if (mh->magic != MH_MAGIC_64) return 0;
    uint64_t slide = im->base - im->pref_base;
    const uint8_t *lc = (const uint8_t *)(mh + 1), *end = lc + mh->sizeofcmds;
    for (uint32_t k = 0; k < mh->ncmds && lc + sizeof(struct load_command) <= end; k++) {
        const struct load_command *c = (const struct load_command *)lc;
        if (c->cmdsize < sizeof *c || lc + c->cmdsize > end) return 0;
        if (c->cmd == LC_SEGMENT_64 && c->cmdsize >= sizeof(struct segment_command_64)) {
            const struct segment_command_64 *sg = (const struct segment_command_64 *)lc;
            uint64_t lo = sg->vmaddr + slide, hi = lo + sg->vmsize;
            if (a >= lo && a + n <= hi) return !(sg->initprot & VM_PROT_WRITE) && (sg->initprot & VM_PROT_READ);
        }
        lc += c->cmdsize;
    }
    return 0;
}

static int run_guest(const char *path, int fd, hao_slice *mapped, const char *mapped_path, int entry, int argc, char **argv, char **envp);
static int refuse(const char *exe, const char *fmt, ...) __attribute__((format(printf, 2, 3)));

/*
 * The file this process runs, from the kernel: the device and inode of the
 * vnode that backs the main executable's Mach-O header (proc_pidinfo's
 * region information about this process), and that vnode's path as the
 * kernel resolves it now (kpath; "" when it has none). Where the query is
 * denied (a sandbox), the pair the kernel put in apple[] at exec answers
 * ("executable_file=FSID,FILEID", which dyld reads for the same purpose; the
 * device is the low word of the file system ID). Neither is a path the
 * caller of exec chose. false: not known.
 */
static bool self_vnode(char **apple, dev_t *dev, ino_t *ino, char *kpath, size_t n)
{
    struct proc_regionwithpathinfo ri;
    uint64_t hdr = (uint64_t)(uintptr_t)_NSGetMachExecuteHeader();
    memset(&ri, 0, sizeof ri);
    kpath[0] = 0;
    if (proc_pidinfo(getpid(), PROC_PIDREGIONPATHINFO, hdr, &ri, sizeof ri) == (int)sizeof ri &&
        ri.prp_prinfo.pri_address <= hdr && hdr - ri.prp_prinfo.pri_address < ri.prp_prinfo.pri_size &&
        ri.prp_vip.vip_vi.vi_stat.vst_ino) {
        *dev = (dev_t)ri.prp_vip.vip_vi.vi_stat.vst_dev;
        *ino = (ino_t)ri.prp_vip.vip_vi.vi_stat.vst_ino;
        ri.prp_vip.vip_path[sizeof ri.prp_vip.vip_path - 1] = 0;
        snprintf(kpath, n, "%s", ri.prp_vip.vip_path);
        return true;
    }
    for (char **a = apple; a && *a; a++) {
        unsigned long long fsid, id;
        char tail;
        if (!strncmp(*a, "executable_file=", 16) && sscanf(*a + 16, "%llx,%llx%c", &fsid, &id, &tail) == 2 && id) {
            *dev = (dev_t)(uint32_t)fsid;
            *ino = (ino_t)id;
            return true;
        }
    }
    return false;
}

/* path names that file now */
static bool names_vnode(const char *path, dev_t dev, ino_t ino)
{
    struct stat st;
    return path && path[0] && stat(path, &st) == 0 && st.st_dev == dev && st.st_ino == ino;
}

static int self_path(char *out, size_t n)
{
    char raw[1100];
    uint32_t sz = sizeof raw;
    if (_NSGetExecutablePath(raw, &sz) != 0) return -1;
    if (!realpath(raw, out)) snprintf(out, n, "%s", raw);
    return 0;
}

/* PATH made absolute as dyld makes the main executable's path (what native
 * _NSGetExecutablePath, CFBundle and NSProcessInfo report): an absolute path
 * as given, else the working directory, "/" and the path without leading
 * "./"; symlinks and ".." are not resolved. */
static void dyld_abs_path(const char *path, char *out, size_t n)
{
    char cwd[1100];
    if (path[0] == '/' || !getcwd(cwd, sizeof cwd)) { snprintf(out, n, "%s", path); return; }
    while (path[0] == '.' && path[1] == '/') path += 2;
    snprintf(out, n, "%s/%s", cwd, path);
}

/* The default set of `hao --aot` with no FILE: the image's list of programs
 * (/usr/lib/hao/aot-list, absolute paths, one per line), else the paths of
 * its embedded programs (the fourth field of /usr/lib/hao/stub-identities).
 * Either file must be root's and writable by no one else, by its mode or an
 * ACL (one that cannot be read counts as granting); its directories are
 * checked by the caller (aot_dir_ok). */
/* fd is a regular file of uid owner that no one else can write: by its mode
 * or an ACL (one that cannot be read counts as granting). */
static bool aot_file_ok(int fd, uid_t owner)
{
    struct stat st;
    acl_t acl = NULL;
    bool ok = fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_uid == owner && !(st.st_mode & 022);
    if (ok) {
        acl = acl_get_fd_np(fd, ACL_TYPE_EXTENDED);
        ok = !hao_aot_acl_allows(acl, errno);   /* none: only ENOENT means no ACL */
    }
    if (acl) acl_free(acl);
    return ok;
}

static FILE *aot_open_list(const char *path, uid_t owner)
{
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return NULL;
    if (!aot_file_ok(fd, owner)) {
        fprintf(stderr, "hao-aot: %s is not a file of uid %u writable only by it: not used\n", path, (unsigned)owner);
        close(fd);
        return NULL;
    }
    FILE *f = fdopen(fd, "r");
    if (!f) close(fd);
    return f;
}

/* Free space for hao --aot --auto, which runs at every start-up until it
 * has cached the default set. It starts only with AOT_AUTO_NEED_MB free on
 * the cache directory's volume beyond AOT_AUTO_KEEP_MB: a full default set
 * writes about 3.5 GB (965 caches of the payload's list). While it runs,
 * it starts no further program once less than AOT_AUTO_KEEP_MB is free
 * (each of the up to four running ones may still finish its cache). Either
 * way it writes no marker, so the next start-up tries again, skipping the
 * caches already valid. HAO_AOT_FREE_MB=N[,N...] (tests) replaces each
 * measurement in turn with the next value, the last one repeated. */
#define AOT_AUTO_NEED_MB 4096
#define AOT_AUTO_KEEP_MB 2048
static bool aot_space_watch;      /* aot_auto: aot_default checks before each program it starts */
static unsigned aot_space_left;   /* programs not started for lack of space */
static unsigned aot_free_reads;

/* Free megabytes on the volume of the directory the caches go to (cache, else
 * this process's default; its nearest existing ancestor while it does not exist). */
static bool aot_free_mb(const char *cache, uint64_t *mb, char *dir, size_t n)
{
    if (cache) snprintf(dir, n, "%s", cache);
    else if (!hao_aot_write_dir(dir, n)) return false;
    const char *v = hao_opt.aot_free_mb;
    if (v[0]) {
        for (unsigned k = 0; k < aot_free_reads && strchr(v, ','); k++) v = strchr(v, ',') + 1;
        aot_free_reads++;
        *mb = strtoull(v, NULL, 10);
        return true;
    }
    char at[PATH_MAX];
    struct statfs fs;
    snprintf(at, sizeof at, "%s", dir);
    while (statfs(at, &fs) != 0) {
        char *sl = strrchr(at, '/');
        if (errno != ENOENT || !sl || !strcmp(at, "/")) return false;
        if (sl == at) at[1] = 0;   /* "/private": "/" next */
        else *sl = 0;
    }
    *mb = (uint64_t)fs.f_bavail * fs.f_bsize >> 20;
    return true;
}

/* Before --auto starts: true when there is room for the default set. */
static bool aot_space_start(void)
{
    uint64_t mb;
    char dir[PATH_MAX];
    if (!aot_free_mb(NULL, &mb, dir, sizeof dir) || mb >= AOT_AUTO_NEED_MB + AOT_AUTO_KEEP_MB) return aot_space_watch = true;
    fprintf(stderr, "hao-aot: --auto: %llu MB free on the volume of %s, %u MB needed: not run, tried again at the next start-up\n",
            (unsigned long long)mb, dir, AOT_AUTO_NEED_MB + AOT_AUTO_KEEP_MB);
    return false;
}

/* Before aot_default starts a program under --auto: true when it must not (and from then on). */
static bool aot_space_stop(const char *cache)
{
    uint64_t mb;
    char dir[PATH_MAX];
    if (!aot_space_watch) return false;
    if (!aot_space_left) {
        if (!aot_free_mb(cache, &mb, dir, sizeof dir) || mb >= AOT_AUTO_KEEP_MB) return false;
        fprintf(stderr, "hao-aot: --auto: %llu MB free on the volume of %s, under %u MB: no further program is started\n",
                (unsigned long long)mb, dir, AOT_AUTO_KEEP_MB);
    }
    aot_space_left++;
    return true;
}

/* DIR (the lists' or the marker's directory) as a canonical path whose every
 * directory from / is owned by root (or, under HAO_AOT_LIST_DIR, the user)
 * and writable by no one else (hao_aot_dir_ok: modes and ACLs); false and a
 * message otherwise. */
static bool aot_dir_ok(const char *dir, char *canon)
{
    char w[512];
    bool test = hao_opt.aot_list_dir[0] != 0;
    if (!realpath(dir, canon)) snprintf(w, sizeof w, "%s: %s", dir, strerror(errno));
    else if (hao_aot_dir_ok(canon, test ? HAO_AOT_EXPLICIT : HAO_AOT_SYS, geteuid(), w, sizeof w)) return true;
    fprintf(stderr, "hao-aot: %s: not used\n", w);
    return false;
}

/* PATH is a Mach-O with no arm64 or arm64e slice: a native program, which hao never runs, so it has no
 * cache to make or check (an image may ship a native build of a program its list still names). */
static bool aot_native_only(const char *path)
{
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return false;
    struct stat st;
    uint64_t off, size;
    uint32_t sub;
    char why[160];
    bool r = fstat(fd, &st) == 0 && S_ISREG(st.st_mode) &&
             !hao_macho_choose_slice(fd, (uint64_t)st.st_size, &off, &size, &sub, why, sizeof why) &&
             !strcmp(why, "no arm64/arm64e slice");
    close(fd);
    return r;
}


/* Installed apps in the default set: aot-apps names, one absolute path per line ('#' starts a comment),
 * an app bundle (or any directory) whose programs hao --aot caches with the image's lists. It is
 * /Library/Application Support/hao/aot-apps, root's and writable only by root, in a directory that passes the
 * system cache directory's checks; under HAO_AOT_LIST_DIR (tests) the one there, the user's. The --auto job
 * includes them, so their caches are made again for each runtime; one added later is built by the next
 * hao --aot run (valid caches are skipped). Caches stay bound to each file's own code identity. */
#define AOT_APPS_DIR "/Library/Application Support/hao"

typedef struct { char **v; size_t n, cap; } aot_paths;

static bool aot_paths_add(aot_paths *p, const char *path)
{
    if (p->n == p->cap) {
        char **q = realloc(p->v, (p->cap = p->cap ? 2 * p->cap : 1024) * sizeof *p->v);
        if (!q) return false;
        p->v = q;
    }
    return (p->v[p->n] = strdup(path)) ? (p->n++, true) : false;
}

static void aot_paths_free(aot_paths *p)
{
    for (size_t i = 0; i < p->n; i++) free(p->v[i]);
    free(p->v);
    *p = (aot_paths){0};
}

/* Does the x86_64 slice at off (size bytes) load libhao (@rpath/libhao.dylib, as hao-stub links it, or
 * /usr/lib/hao/libhao.dylib): an embedded hao stub (tools/hao-embed), whose file's ARM program hao runs. */
static bool aot_names_libhao(const uint8_t *name, uint32_t n)
{
    static const char *const libs[] = {"@rpath/libhao.dylib", "/usr/lib/hao/libhao.dylib"};
    for (int k = 0; k < 2; k++) {
        size_t l = strlen(libs[k]) + 1;
        if (n >= l && !memcmp(name, libs[k], l)) return true;
    }
    return false;
}

static bool aot_slice_is_stub(int fd, uint64_t off, uint64_t size)
{
    struct mach_header_64 h;
    if (size < sizeof h || pread(fd, &h, sizeof h, (off_t)off) != (ssize_t)sizeof h || h.magic != MH_MAGIC_64 ||
        h.cputype != CPU_TYPE_X86_64 || h.sizeofcmds > (1u << 20) || sizeof h + (uint64_t)h.sizeofcmds > size)
        return false;
    uint8_t *lc = malloc(h.sizeofcmds ? h.sizeofcmds : 1);
    bool stub = false;
    if (lc && pread(fd, lc, h.sizeofcmds, (off_t)(off + sizeof h)) == (ssize_t)h.sizeofcmds) {
        uint32_t at = 0;
        for (uint32_t k = 0; k < h.ncmds && !stub; k++) {
            struct load_command c;
            if (h.sizeofcmds - at < sizeof c) break;
            memcpy(&c, lc + at, sizeof c);
            if (c.cmdsize < sizeof c || c.cmdsize > h.sizeofcmds - at) break;
            if ((c.cmd == LC_LOAD_DYLIB || c.cmd == LC_LOAD_WEAK_DYLIB) && c.cmdsize >= sizeof(struct dylib_command)) {
                struct dylib_command d;
                memcpy(&d, lc + at, sizeof d);
                uint32_t o = d.dylib.name.offset;
                stub = o < c.cmdsize && aot_names_libhao(lc + at + o, c.cmdsize - o);
            }
            at += c.cmdsize;
        }
    }
    free(lc);
    return stub;
}

/* Is the arm64 slice at off (size bytes) a program, library or bundle built for macOS (or Mac Catalyst): not a
 * static archive, an object file, or code for iOS, an iOS simulator or another device, which an app such as Xcode
 * carries but never runs on this Mac. A slice that names no platform counts as macOS. */
static bool aot_arm_slice_runs(int fd, uint64_t off, uint64_t size)
{
    struct mach_header_64 h;
    if (size < sizeof h || pread(fd, &h, sizeof h, (off_t)off) != (ssize_t)sizeof h || h.magic != MH_MAGIC_64 ||
        h.cputype != CPU_TYPE_ARM64 || (h.filetype != MH_EXECUTE && h.filetype != MH_DYLIB && h.filetype != MH_BUNDLE) ||
        h.sizeofcmds > (1u << 20) || sizeof h + (uint64_t)h.sizeofcmds > size)
        return false;
    uint8_t *lc = malloc(h.sizeofcmds ? h.sizeofcmds : 1);
    bool ok = lc && pread(fd, lc, h.sizeofcmds, (off_t)(off + sizeof h)) == (ssize_t)h.sizeofcmds;
    for (uint32_t k = 0, at = 0; ok && k < h.ncmds; k++) {
        struct load_command c;
        if (h.sizeofcmds - at < sizeof c) break;
        memcpy(&c, lc + at, sizeof c);
        if (c.cmdsize < sizeof c || c.cmdsize > h.sizeofcmds - at) break;
        if (c.cmd == LC_BUILD_VERSION && c.cmdsize >= sizeof(struct build_version_command)) {
            struct build_version_command b;
            memcpy(&b, lc + at, sizeof b);
            ok = b.platform == PLATFORM_MACOS || b.platform == PLATFORM_MACCATALYST;
            break;
        }
        if (c.cmd == LC_VERSION_MIN_IPHONEOS || c.cmd == LC_VERSION_MIN_TVOS || c.cmd == LC_VERSION_MIN_WATCHOS) { ok = false; break; }
        at += c.cmdsize;
    }
    free(lc);
    return ok;
}

/* Whether hao runs the Mach-O at fd: an arm64 or arm64e slice that runs on macOS (aot_arm_slice_runs), and no
 * x86_64 slice or one that is a hao stub. A universal file's x86_64 slice runs natively, so its ARM slice needs
 * no cache. */
static bool aot_app_program(int fd, uint64_t fsize)
{
    uint32_t magic;
    if (pread(fd, &magic, 4, 0) != 4) return false;
    if (magic == MH_MAGIC_64) return aot_arm_slice_runs(fd, 0, fsize);
    bool fat64 = magic == FAT_CIGAM_64;
    if (magic != FAT_CIGAM && !fat64) return false;
    uint32_t n;
    if (pread(fd, &n, 4, 4) != 4 || (n = OSSwapBigToHostInt32(n)) == 0 || n > 32) return false;
    bool arm = false, x86 = false;
    uint64_t xoff = 0, xsize = 0, aoff = 0, asize = 0;
    for (uint32_t k = 0; k < n; k++) {
        uint32_t cpu;
        uint64_t off, size;
        if (fat64) {
            struct fat_arch_64 a;
            if (pread(fd, &a, sizeof a, (off_t)(8 + (uint64_t)k * sizeof a)) != (ssize_t)sizeof a) return false;
            cpu = OSSwapBigToHostInt32((uint32_t)a.cputype);
            off = OSSwapBigToHostInt64(a.offset);
            size = OSSwapBigToHostInt64(a.size);
        } else {
            struct fat_arch a;
            if (pread(fd, &a, sizeof a, (off_t)(8 + (uint64_t)k * sizeof a)) != (ssize_t)sizeof a) return false;
            cpu = OSSwapBigToHostInt32((uint32_t)a.cputype);
            off = OSSwapBigToHostInt32(a.offset);
            size = OSSwapBigToHostInt32(a.size);
        }
        if (off > fsize || size > fsize - off) return false;
        if (cpu == CPU_TYPE_ARM64 && !arm) { arm = true; aoff = off; asize = size; }
        else if (cpu == CPU_TYPE_X86_64) { x86 = true; xoff = off; xsize = size; }
    }
    return arm && aot_arm_slice_runs(fd, aoff, asize) && (!x86 || aot_slice_is_stub(fd, xoff, xsize));
}

/* Add the programs hao runs inside ROOT (an app bundle or any directory): regular files only, symbolic
 * links not followed, one volume. Returns how many, or -1 when ROOT cannot be walked. */
static long aot_expand(const char *root, aot_paths *out)
{
    char *const roots[] = {(char *)root, NULL};
    FTS *t = fts_open(roots, FTS_PHYSICAL | FTS_NOCHDIR | FTS_XDEV, NULL);
    if (!t) return -1;
    long n = 0;
    for (FTSENT *e; (e = fts_read(t));) {
        if (e->fts_info != FTS_F || !e->fts_statp || e->fts_statp->st_size < 4096) continue;
        int fd = open(e->fts_path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
        if (fd < 0) continue;
        struct stat st;
        bool prog = fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && aot_app_program(fd, (uint64_t)st.st_size);
        close(fd);
        if (prog) {
            if (!aot_paths_add(out, e->fts_path)) { fts_close(t); return -1; }
            n++;
        }
    }
    fts_close(t);
    return n;
}

/* The programs of the apps aot-apps names, added to out; *apps counts the apps, *missing the entries that name
 * nothing there. Silent when there is no list. */
static void aot_apps(aot_paths *out, unsigned *apps, int *missing, bool *unread)
{
    bool test = hao_opt.aot_list_dir[0] != 0;
    const char *dir = test ? hao_opt.aot_list_dir : AOT_APPS_DIR;
    char canon[PATH_MAX], lpath[PATH_MAX + 16], w[512];
    if (!realpath(dir, canon)) return;
    snprintf(lpath, sizeof lpath, "%s/aot-apps", canon);
    struct stat st;
    if (lstat(lpath, &st) != 0) return;
    if (!hao_aot_dir_ok(canon, test ? HAO_AOT_EXPLICIT : HAO_AOT_SYS, geteuid(), w, sizeof w)) {
        fprintf(stderr, "hao-aot: %s: not used (%s)\n", lpath, w);
        return;
    }
    FILE *f = aot_open_list(lpath, test ? geteuid() : 0);
    if (!f) return;
    char *line = NULL;
    size_t cap = 0;
    ssize_t len;
    while ((len = getline(&line, &cap, f)) > 0) {
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r' || line[len - 1] == ' ')) line[--len] = 0;
        if (!line[0] || line[0] == '#') continue;
        long n = line[0] == '/' && lstat(line, &st) == 0 && S_ISDIR(st.st_mode) ? aot_expand(line, out) : -1;
        if (n < 0) { missing[0]++; fprintf(stderr, "hao-aot: aot-apps: %s: not an app or directory here\n", line); continue; }
        apps[0]++;
        fprintf(stderr, "hao-aot: aot-apps: %s: %ld programs\n", line, n);
    }
    free(line);
    if (ferror(f)) { *unread = true; fprintf(stderr, "hao-aot: %s: read error\n", lpath); }
    fclose(f);
}

/* strict (--auto): a list that cannot be read to its end, or a listed file
 * that is not there, fails the run as a failed program does. */
static int aot_default(const char *cache, bool check, bool strict, const char *cpu_spec, uint64_t cpu, aot_paths *given)
{
    hao_opts_init(NULL);
    char **paths = NULL;
    size_t np = 0;
    int missing = 0;
    bool unread = false, stubs = false;
    unsigned apps = 0;
    char lpath[1100] = "", spath[1100] = "", self[1100];
    if (self_path(self, sizeof self) != 0) { fprintf(stderr, "hao-aot: cannot find this program's path\n"); return 1; }
    if (given) {   /* hao --aot FOLDER...: the programs found there, run as the default set is */
        paths = given->v;
        np = given->n;
        *given = (aot_paths){0};
        goto run;
    }
    const char *ldir = hao_opt.aot_list_dir[0] ? hao_opt.aot_list_dir : "/usr/lib/hao";
    char dir[PATH_MAX];
    bool dir_ok = aot_dir_ok(ldir, dir);
    uid_t owner = hao_opt.aot_list_dir[0] ? geteuid() : 0;
    snprintf(lpath, sizeof lpath, "%s/aot-list", dir_ok ? dir : ldir);
    snprintf(spath, sizeof spath, "%s/stub-identities", dir_ok ? dir : ldir);
    FILE *f = dir_ok ? aot_open_list(lpath, owner) : NULL;
    if (dir_ok && !f && (f = aot_open_list(spath, owner))) stubs = true;
    if (!f) { fprintf(stderr, "hao-aot: no FILE given and neither %s nor %s is usable\n", lpath, spath); return 1; }
    char *line = NULL;
    size_t cap = 0, pcap = 0;
    ssize_t len;
    while ((len = getline(&line, &cap, f)) > 0) {
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = 0;
        char *p = line;
        if (!p[0] || p[0] == '#') continue;
        if (stubs) {
            for (int k = 0; k < 3; k++) {
                while (*p && *p != ' ') p++;
                while (*p == ' ') p++;
            }
            if (!*p) continue;
        }
        char path[PATH_MAX];
        struct stat st;
        if (snprintf(path, sizeof path, "%s%s", p[0] == '/' ? "" : "/", p) >= (int)sizeof path || lstat(path, &st) != 0 ||
            !S_ISREG(st.st_mode)) { missing++; continue; }
        if (np == pcap) {
            char **q = realloc(paths, (pcap = pcap ? 2 * pcap : 1024) * sizeof *paths);
            if (!q) { fprintf(stderr, "hao-aot: out of memory\n"); return 1; }
            paths = q;
        }
        if (!(paths[np] = strdup(path))) { fprintf(stderr, "hao-aot: out of memory\n"); return 1; }
        np++;
    }
    free(line);
    unread = ferror(f);
    if (unread) fprintf(stderr, "hao-aot: %s: read error\n", stubs ? spath : lpath);
    fclose(f);
    {
        aot_paths all = {paths, np, pcap};
        aot_apps(&all, &apps, &missing, &unread);
        paths = all.v;
        np = all.n;
    }
run:;
    int jobs = 1;
    size_t jl = sizeof jobs;
    if (sysctlbyname("hw.activecpu", &jobs, &jl, NULL, 0) != 0 || jobs < 1) jobs = 1;
    if (jobs > 4) jobs = 4;
    char named[1200];
    if (given) snprintf(named, sizeof named, "the folders given hold");
    else snprintf(named, sizeof named, "%s%s names", apps ? "aot-apps and " : "", stubs ? spath : lpath);
    if (check) fprintf(stderr, "hao-aot: %s: checking the %zu programs %s\n", given ? "folders given" : "no FILE given", np, named);
    else fprintf(stderr, "hao-aot: %s: the %zu programs %s, %d at a time\n", given ? "folders given" : "no FILE given", np, named, jobs);
    int running = 0, ok = 0, failed = 0, valid = 0, absent = 0, stale = 0, native = 0;
    for (size_t i = 0; i <= np; i++) {
        if (i < np) {
            if (aot_native_only(paths[i])) {
                native++;
                fprintf(stderr, "hao-aot: [%zu/%zu] %s: native (no arm64 slice), nothing to cache\n", i + 1, np, paths[i]);
                continue;
            }
            int r = hao_aot_check_file(paths[i], cache, false, cpu);
            if (check) {
                const char *what = r == 0 ? "valid" : r == 3 ? "missing" : r == 4 ? "stale" : "not checkable";
                fprintf(stderr, "hao-aot: [%zu/%zu] %s: %s\n", i + 1, np, paths[i], what);
                if (r == 0) valid++; else if (r == 3) absent++; else if (r == 4) stale++; else failed++;
                continue;
            }
            if (r == 0) { valid++; fprintf(stderr, "hao-aot: [%zu/%zu] %s: valid, skipped\n", i + 1, np, paths[i]); continue; }
            if (aot_space_stop(cache)) continue;
            fprintf(stderr, "hao-aot: [%zu/%zu] %s\n", i + 1, np, paths[i]);
            char *av[8], cpu_arg[80];
            int n = 0;
            av[n++] = self;
            av[n++] = "--aot";
            if (cache) { av[n++] = "--cache"; av[n++] = (char *)cache; }
            if (cpu_spec) { snprintf(cpu_arg, sizeof cpu_arg, "--cpu=%s", cpu_spec); av[n++] = cpu_arg; }
            av[n++] = "--";
            av[n++] = paths[i];
            av[n] = NULL;
            pid_t pid;
            if (posix_spawn(&pid, self, NULL, NULL, av, *_NSGetEnviron()) != 0) failed++;
            else running++;
        }
        while (running > 0 && (running >= jobs || i == np)) {
            int status;
            pid_t w = wait(&status);
            if (w < 0) { if (errno == EINTR) continue; running = 0; break; }
            running--;
            if (WIFEXITED(status) && WEXITSTATUS(status) == 0) ok++;
            else failed++;
        }
    }
    for (size_t i = 0; i < np; i++) free(paths[i]);
    free(paths);
    if (check) {
        fprintf(stderr, "hao-aot: %d valid, %d missing, %d stale, %d not checkable, %d listed but not present, %d native\n", valid,
                absent, stale, failed, missing, native);
        return (absent || stale || failed) ? 1 : 0;
    }
    fprintf(stderr, "hao-aot: %d programs cached, %d already valid, %d failed, %d listed but not present, %d native\n", ok, valid,
            failed, missing, native);
    return failed || unread || (strict && missing) ? 1 : 0;
}

/* hao --aot --auto (the hao.aot LaunchDaemon, root): once a user is logged in, the default set, then a marker
 * naming this libhao's generation, so it runs again only after libhao changes (an update). Under HAO_AOT_LIST_DIR
 * (tests) the marker is kept there, any user may run it, and it does not wait. */
static int aot_auto(void)
{
    hao_opts_init(NULL);
    bool test = hao_opt.aot_list_dir[0] != 0;
    if (!test && geteuid() != 0) { fprintf(stderr, "hao-aot: --auto runs as root\n"); return 1; }
    uint8_t g[16];
    if (!hao_aot_generation(g)) { fprintf(stderr, "hao-aot: this hao build has no LC_UUID\n"); return 1; }
    char want[64], have[64] = "", marker[PATH_MAX + 16], tmp[PATH_MAX + 32], mdir[PATH_MAX];
    int l = snprintf(want, sizeof want, "libhao ");
    for (int k = 0; k < 16; k++) l += snprintf(want + l, sizeof want - (size_t)l, "%02x", g[k]);
    if (!aot_dir_ok(test ? hao_opt.aot_list_dir : HAO_AOT_SYS_DIR, mdir)) return 1;
    snprintf(marker, sizeof marker, "%s/auto-aot.done", mdir);
    uid_t owner = test ? geteuid() : 0;
    int fd = open(marker, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd >= 0 && !aot_file_ok(fd, owner)) {   /* a marker others could have written says nothing */
        fprintf(stderr, "hao-aot: --auto: %s is not a file of uid %u writable only by it: ignored\n", marker, (unsigned)owner);
        close(fd);
        fd = -1;
    }
    if (fd >= 0) {
        ssize_t n = read(fd, have, sizeof have - 1);
        close(fd);
        have[n > 0 ? n : 0] = 0;
        char *nl = strchr(have, '\n');
        if (nl) *nl = 0;
        if (!strcmp(have, want)) { fprintf(stderr, "hao-aot: --auto: done already for %s\n", want); return 0; }
    }
    if (!test) {
        struct stat st;
        while (stat("/dev/console", &st) != 0 || st.st_uid < 501) sleep(30);
        sleep(120);   /* the first login's own start-up first */
    }
    if (!aot_space_start()) return 0;
    fprintf(stderr, "hao-aot: --auto: start for %s\n", want);
    int rc = aot_default(NULL, false, true, NULL, hao_cpu_features(), NULL);
    if (aot_space_left) {
        fprintf(stderr, "hao-aot: --auto: %u programs not started for lack of space: tried again at the next start-up\n", aot_space_left);
        return rc;
    }
    if (rc) {   /* no marker: the next start-up tries again (valid caches are skipped) */
        fprintf(stderr, "hao-aot: --auto: some programs failed or were not found (see above): not marked done for %s\n", want);
        return rc;
    }
    snprintf(tmp, sizeof tmp, "%s.tmp", marker);
    fd = open(tmp, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
    if (fd < 0 && errno == EEXIST && unlink(tmp) == 0)   /* left by a run that stopped; the directory is checked */
        fd = open(tmp, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
    if (fd < 0) { fprintf(stderr, "hao-aot: --auto: %s: %s\n", tmp, strerror(errno)); return 1; }
    char line[96];
    int m = snprintf(line, sizeof line, "%s\n", want);
    bool ok = write(fd, line, (size_t)m) == m;
    if (close(fd) != 0 || !ok || rename(tmp, marker) != 0) { fprintf(stderr, "hao-aot: --auto: cannot write %s\n", marker); unlink(tmp); return 1; }
    fprintf(stderr, "hao-aot: --auto: done for %s\n", want);
    return 0;
}

static int aot_main(int argc, char **argv)
{
    /* hao --aot [--cache DIR] [--cpu=SPEC] [--] BINARY...: generate AOT caches (no execution).
     * --cache names the output directory on the command line: a guarded
     * process (root, for one) ignores HAO_CACHE, and would otherwise write
     * into the system directory of the machine it runs on.
     * --cpu names the optional CPU features the code may use (hao/cpufeat.h):
     * host (the default), baseline (the Ivy Bridge set every supported Mac
     * has; what release payloads use, so their caches do not depend on the
     * build machine) or a hexadecimal mask. Each can only drop features this
     * host has: a cache is never made with code this machine cannot run. */
    int bad = 0, k = 2;
    const char *cache = NULL, *cpu_spec = NULL;
    bool check = false, mapped = false;
    if (argc == 3 && !strcmp(argv[k], "--auto")) return aot_auto();
    char abs[PATH_MAX];
    for (; k < argc; k++) {
        if (!strcmp(argv[k], "--check")) check = true;
        else if (!strcmp(argv[k], "--mapped-input")) mapped = true;
        else if (!strncmp(argv[k], "--cpu=", 6) && argv[k][6]) cpu_spec = argv[k] + 6;
        else if (!strcmp(argv[k], "--cache")) {
            if (k + 1 >= argc || !argv[k + 1][0]) usage();
            cache = argv[++k];
            if (cache[0] != '/') {          /* relative to where the command was typed */
                char cwd[PATH_MAX];
                if (!getcwd(cwd, sizeof cwd) || snprintf(abs, sizeof abs, "%s/%s", cwd, cache) >= (int)sizeof abs) {
                    fprintf(stderr, "hao-aot: --cache %s: cannot make the path absolute\n", cache);
                    return 1;
                }
                cache = abs;
            }
        } else break;
    }
    hao_opts_init(NULL);
    uint64_t cpu = hao_cpu_features();
    if (cpu_spec) {
        char why[160];
        if (!hao_cpu_profile_parse(cpu_spec, cpu, &cpu, why, sizeof why)) { fprintf(stderr, "hao-aot: %s\n", why); return 64; }
    }
    if (k < argc && !strcmp(argv[k], "--")) k++;
    if (mapped && (check || !cache || k >= argc)) { fprintf(stderr, "hao-aot: --mapped-input requires --cache DIR and FILE\n"); return 64; }
    if (k >= argc) return aot_default(cache, check, false, cpu_spec, cpu, NULL);
    /* a folder (an app bundle) among the FILEs: every program hao runs in it, with the other FILEs, run as the
     * default set is (several at a time, valid caches skipped) */
    bool folders = false;
    for (int j = k; j < argc; j++) { struct stat st; if (stat(argv[j], &st) == 0 && S_ISDIR(st.st_mode)) folders = true; }
    if (folders && mapped) { fprintf(stderr, "hao-aot: --mapped-input takes FILEs, not folders\n"); return 64; }
    if (folders) {
        aot_paths set = {0};
        for (; k < argc; k++) {
            struct stat st;
            char real[PATH_MAX];
            if (!realpath(argv[k], real) || lstat(real, &st) != 0) { fprintf(stderr, "hao-aot: %s: not found\n", argv[k]); aot_paths_free(&set); return 1; }
            long n = S_ISDIR(st.st_mode) ? aot_expand(real, &set) : (aot_paths_add(&set, real) ? 1 : -1);
            if (n < 0) { fprintf(stderr, "hao-aot: %s: cannot be read\n", argv[k]); aot_paths_free(&set); return 1; }
            if (S_ISDIR(st.st_mode)) fprintf(stderr, "hao-aot: %s: %ld programs\n", real, n);
        }
        return aot_default(cache, check, false, cpu_spec, cpu, &set);
    }
    hao_opts_init(NULL);
    hao_verbose = 1;
    if (check) {
        int worst = 0;
        for (; k < argc; k++) {
            int r = hao_aot_check_file(argv[k], cache, true, cpu);
            if (r < 0) worst = 1;
            else if (r > worst && worst != 1) worst = r;
        }
        return worst;
    }
    for (; k < argc; k++)
        if (hao_aot_generate_file_format(argv[k], true, cache, cpu, mapped) < 0) bad++;   /* maps a private copy of the file (jit.c) */
    return bad ? 1 : 0;
}

/* Explicit developer mode only: this root selects library representation,
 * never kernel identity. Canonical paths keep aliases outside the domain. */
static const char *cli_app_domain(int fd, const char *path, char root[1024])
{
    struct stat st;
    char canonical[PATH_MAX];
    if (fstat(fd, &st) || !realpath(path, canonical) || !names_vnode(canonical, st.st_dev, st.st_ino))
        return "cannot identify untouched app executable";
    if (!(st.st_mode & 0111) || access(canonical, X_OK)) return "untouched app file is not executable";
    const char *end = strstr(canonical, ".app/Contents/");
    if (!end) return "--arm-app requires an executable inside an application bundle";
    size_t len = (size_t)(end - canonical) + strlen(".app");
    if (len >= 1024) return "application path is too long";
    for (uint32_t i = 0; i < _dyld_image_count(); i++) {
        const char *name = _dyld_get_image_name(i);
        char real[PATH_MAX];
        if (name && realpath(name, real) && !strncmp(real, canonical, len) && real[len] == '/')
            return "untouched ARM app already contains a native mapped library";
    }
    memcpy(root, canonical, len);
    root[len] = 0;
    return NULL;
}

static bool cli_app_injected(char **envp)
{
    for (char **e = envp; e && *e; e++)
        if (!strncmp(*e, "DYLD_", 5)) return true;
    return false;
}

/*
 * CLI / kext-launcher form: hao [opts] PROGRAM ARGS...
 * The process is hao, so it re-execs itself with the guest's argv and the
 * tag-obfuscation switch; the second stage finds HAO_EXEC and runs the
 * guest. libhao_identity.dylib (linked by hao, so its dyld interposers apply
 * process-wide while the main executable stays dyld image 0) presents the
 * guest's path and its carried sections to native code.
 *
 * Anyone can start hao as its own second stage, so the hand-off carries a
 * path and switches and no trust: stage 2 opens the file, checks the
 * guest's signature on that descriptor (guest_sig.c) and loads the image
 * from it. Stage 1 checks nothing.
 */
/* Capability, not authority: an older runtime's argument parser cannot
 * consume the identity library's early routed-argument snapshot. */
const int hao_cli_routed_start_version = 1;
int hao_cli_main(int argc, char **argv, char **envp)
{
    hao_phase_mark();
    const char *early_path = NULL;
    bool (*early)(int *, char ***, const char **) = dlsym(RTLD_DEFAULT, "hao_identity_routed_start");
    bool routed = early && early(&argc, &argv, &early_path);
    if (routed && plain_tags() != 1) {
        /* The requested switch was not effective before libobjc startup.
         * Retain the ordinary second stage; never run with obfuscated tags. */
        char self[1100];
        if (self_path(self, sizeof self) != 0) return 126;
        argv[0] = (char *)early_path;
        setenv("HAO_EXEC", early_path, 1);
        setenv("HAO_EXEC_FLAGS", "", 1);
        setenv(HAO_TAG_ENV, "YES", 1);
        execv(self, argv);
        perror("hao: re-exec");
        return 126;
    }
    /* HAO_EXEC is stage 1's hand-off to stage 2, which stage 1 runs with
     * argv[0] = the program: it is the absolute path stage 1 made of that
     * argv[0]. Any other HAO_EXEC was not set by stage 1 for this exec:
     * drop it and start at stage 1. (The comparison is of the two strings,
     * not of the files they name: a program that does not exist is still
     * stage 2's to report, not a reason to read its arguments as hao's.) */
    const char *path = routed ? early_path : getenv("HAO_EXEC");
    char own[1100] = "";
    if (path && argc >= 1 && argv[0]) dyld_abs_path(argv[0], own, sizeof own);
    if (!routed && path && (path[0] != '/' || strcmp(own, path) != 0)) {
        unsetenv("HAO_EXEC");
        path = NULL;
    }
    if (!path) {
        if (argc >= 2 && !strcmp(argv[1], "--aot")) return aot_main(argc, argv);
        if (argc >= 2 && (!strcmp(argv[1], "--defs-check") || !strcmp(argv[1], "--defs-formats")))
            return hao_defs_check_main(argc, argv);
        /* The options go to stage 2 as letters (v, V, i, s, u, as in
         * HAO_FLAGS) in HAO_EXEC_FLAGS, apart from an inherited HAO_FLAGS:
         * stage 2 honours each where its tier honours the environment
         * switch of the same effect, while HAO_FLAGS is all or nothing
         * (trust.c). HaoExec's "#! /usr/libexec/hao --" line makes the
         * routed file argv[i] after "--", so a file named like an option is
         * still the program. */
        static const char letters[] = "vVisua";
        bool on[sizeof letters - 1] = {false};
        int i = 1;
        for (; i < argc && argv[i][0] == '-'; i++) {
            if (!strcmp(argv[i], "-v")) on[0] = true;
            else if (!strcmp(argv[i], "-vv")) on[0] = on[1] = true;
            else if (!strcmp(argv[i], "--interp")) on[2] = true;
            else if (!strcmp(argv[i], "--stats")) on[3] = true;
            else if (!strcmp(argv[i], "--allow-unsigned")) on[4] = true;
            else if (!strcmp(argv[i], "--arm-app")) on[5] = true;
            else if (!strcmp(argv[i], "--")) { i++; break; }
            else usage();
        }
        if (i >= argc) usage();
        if (on[5] && cli_app_injected(*_NSGetEnviron()))
            return refuse(argv[i], "--arm-app does not support DYLD environment overrides");
        char flags[sizeof letters] = "";
        for (size_t k = 0, n = 0; k < sizeof on; k++) if (on[k]) flags[n++] = letters[k];
        char self[1100];
        if (self_path(self, sizeof self) != 0) { fprintf(stderr, "hao: cannot find own path\n"); return 126; }
        /* The guest's path as dyld would present it had the kernel run the program. */
        char abs[1100];
        dyld_abs_path(argv[i], abs, sizeof abs);
        setenv("HAO_EXEC", abs, 1);
        setenv("HAO_EXEC_FLAGS", flags, 1);
        setenv(HAO_TAG_ENV, "YES", 1);
        execv(self, argv + i);
        perror("hao: re-exec");
        return 126;
    }
    char guest_path[1100];
    snprintf(guest_path, sizeof guest_path, "%s", path);
    /* The extra handoff letter requests representation only. Eligibility
     * is checked below on the snapshot, regardless of the caller of stage 2. */
    const char *cli_flags = routed ? NULL : getenv("HAO_EXEC_FLAGS");
    bool arm_app = cli_flags && strchr(cli_flags, 'a');
    hao_opts_init_cli(getenv("HAO_FLAGS"), cli_flags);
    unsetenv("HAO_EXEC");
    unsetenv("HAO_EXEC_FLAGS");
    unsetenv("HAO_FLAGS");
    unsetenv(HAO_TAG_ENV);
    /* a hand-off stage 1 did not make may lack the switch */
    if (plain_tags() == 0) {
        hao_diag_prefix(HAO_DIAG);
        fprintf(HAO_DIAG, "%s: started without " HAO_TAG_ENV " (not by `hao PROGRAM`): ObjC tagged pointers are "
                "obfuscated, which translated ObjC and Swift code does not handle\n", guest_path);
    }
    /* This process has hao's code identity, not the guest's, and nothing
     * before this point is evidence about the file: check the guest's own
     * signature here (guest_sig.c), on the descriptor run_guest hands to
     * the loader. */
    /* A routed exec: the kernel's own descriptor of the file it ran (HaoExec, include/hao/execfd.h), which a
     * sandbox that allows the exec but not reading the file does not stop; else the path. */
    int fd = hao_exec_fd_take(guest_path);
    if (fd < 0) fd = open(guest_path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return refuse(guest_path, "open %s: %s", guest_path, strerror(errno));
    char app_root[1024] = "";
    if (arm_app) {
        const char *why = cli_app_injected(*_NSGetEnviron()) ? "--arm-app does not support DYLD environment overrides" :
                          cli_app_domain(fd, guest_path, app_root);
        if (why) { close(fd); return refuse(guest_path, "%s", why); }
    }
    if ((arm_app ? hao_guest_sig_enforce_app(fd, guest_path) : hao_guest_sig_enforce(fd, guest_path)) != 0) {
        close(fd);
        return 126;
    }
    /* HaoExec's interpreter route discards the caller's argv[0]. An
     * instrumented parent carries it as untrusted argument data, bound to
     * the file actually opened here. It never chooses the guest or relaxes
     * its signature policy. Keep the stage-two identity gate above intact. */
    const char *routed_path = getenv("HAO_ROUTED_PATH");
    const char *routed_arg = getenv("HAO_ROUTED_ARGV0");
    char routed_file[MAXPATHLEN];
    char *original_arg = NULL;
    if (argc && routed_path && routed_arg && fcntl(fd, F_GETPATH, routed_file) == 0 &&
        !strcmp(routed_path, routed_file)) {
        original_arg = strdup(routed_arg);
        if (!original_arg) { close(fd); return refuse(guest_path, "cannot preserve argv[0]: out of memory"); }
    }
    unsetenv("HAO_ROUTED_PATH");
    unsetenv("HAO_ROUTED_ARGV0");
    if (original_arg) argv[0] = original_arg; /* process-lifetime argv storage */
    if (arm_app) memcpy(hao_app_domain_root, app_root, strlen(app_root) + 1);
    /* The kernel named this process after hao's file. Its long name (p_name:
     * proc_name, proc_pidinfo's pbi_name) is settable, as setprogname does:
     * give it the program file's own name, as an exec of the program would.
     * p_comm stays "hao". */
    char real[MAXPATHLEN];
    const char *base = fcntl(fd, F_GETPATH, real) == 0 ? real : guest_path;
    base = strrchr(base, '/') ? strrchr(base, '/') + 1 : base;
    int procname[2] = {CTL_KERN, KERN_PROCNAME};
    sysctl(procname, 2, NULL, NULL, (void *)base, strlen(base));
    return run_guest(guest_path, fd, NULL, NULL, HAO_ENTRY_CLI, argc, argv, envp);
}


/*
 * Embedded form: this process's main executable is a fat file whose x86_64
 * slice is the hao stub and whose arm64e slice is the program itself. The
 * kernel already recorded the program's path, name and code signature
 * (the stub slice is signed with the program's identifier and
 * entitlements, and carries the sections native code reads from the main
 * executable: tools/hao-embed CARRY), so no identity interposition is
 * needed. The ObjC tagged-pointer switch must be on before libobjc
 * initialises. A translated parent's exec passes it (process_identity.c),
 * so libobjc's obfuscator is already zero at main and the program runs in
 * the process its parent exec'd: launchd, RunningBoard and LaunchServices
 * see one exec per spawn, as natively. Otherwise (a native parent) one
 * re-exec sets it; it execs the path the kernel was given (apple[]
 * "executable_path="), so the process name and dyld's executable path stay
 * what the caller's exec made them. If that path no longer names this file
 * (a link repointed since the exec), it execs the vnode's own path as the
 * kernel resolves it, and never another file.
 *
 * A process whose credentials changed at exec (set-user-ID, set-group-ID)
 * does not re-exec: a second exec by path would hand the caller, who may
 * own a link in that path, the choice of what runs with those credentials,
 * and where issetugid() is set libobjc ignores its environment, so the
 * switch could not take effect anyway. Such a program runs with obfuscated
 * tagged pointers unless its stub is marked __hao_noreexec
 * (docs/security-model.md, limitations).
 *
 * The ARM slice is read from a descriptor proven to be the file the kernel
 * is running (self_vnode), never from whatever the executable's path names
 * by the time it is opened.
 */
/*
 * PID 1 (launchd) starts with no descriptors: hao's own diagnostics go to
 * the console on a high close-on-exec descriptor. Its switches come from the
 * boot arguments (hao_opts_parse: hao=FLAGS with v/V/i/s as for the CLI,
 * hao_verbose=N, and hao_<knob>=1 as in every process).
 */
static void pid1_setup(void)
{
    if (fcntl(2, F_GETFD) == -1) {
        int fd = open("/dev/console", O_WRONLY | O_NOCTTY | O_CLOEXEC);
        if (fd >= 0) {
            int hi = fcntl(fd, F_DUPFD_CLOEXEC, 200);
            if (hi >= 0) { close(fd); fd = hi; }
            FILE *f = fdopen(fd, "w");
            if (f) { setvbuf(f, NULL, _IOLBF, 0); stderr = f; }
        }
    }
}

static void pid1_report(void)
{
    char on[256] = "";
    static const struct { const char *n; const bool *v; } k[] = {
        {"nx_stats", &hao_opt.nx_stats}, {"crash_trace", &hao_opt.crash_trace}, {"jit_helpers_only", &hao_opt.jit_helpers_only},
        {"no_aot", &hao_opt.no_aot}, {"no_chain", &hao_opt.no_chain}, {"no_msgsend", &hao_opt.no_msgsend},
        {"no_closures", &hao_opt.no_closures}, {"no_swiftreg", &hao_opt.no_swiftreg},
        {"no_block_thunks", &hao_opt.no_block_thunks}, {"aot_learn", &hao_opt.aot_learn}, {"aot_use", &hao_opt.aot_use},
        {"no_libval", &hao_opt.no_libval}, {"bridge_stats", &hao_opt.bridge_stats}, {"bridge_check", &hao_opt.bridge_check},
        {"no_ifunits", &hao_opt.no_ifunits}, {"libval_user", &hao_opt.libval_user}};
    for (size_t i = 0; i < sizeof k / sizeof k[0]; i++)
        if (*k[i].v) snprintf(on + strlen(on), sizeof on - strlen(on), "%s%s", on[0] ? "," : "", k[i].n);
    fprintf(stderr, "hao: PID 1 running translated (verbose=%d jit=%d opts=%s)\n", hao_opt.verbose, !hao_opt.interp,
            on[0] ? on : "none");
}

/* A start-up refusal: the line to hao's diagnostics, and its public record (hao_refusal_record, kind
 * startup, keyed by the program's path) for the unified log (a sandboxed daemon's stderr goes nowhere and
 * its private records show nothing); status 126. */
static int refuse(const char *exe, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static int refuse(const char *exe, const char *fmt, ...)
{
    char line[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(line, sizeof line, fmt, ap);
    va_end(ap);
    hao_diag_prefix(HAO_DIAG);
    fprintf(HAO_DIAG, "%s\n", line);
    fflush(HAO_DIAG);
    hao_refusal_log_init();
    hao_refusal_record("startup", exe, line);
    return 126;
}

int hao_self_main(int argc, char **argv, char **envp, char **apple)
{
    char exe[1100], vpath[MAXPATHLEN], self[64];
    hao_phase_mark();
    int pid1 = getpid() == 1;
    if (pid1) pid1_setup();
    uint32_t esz = sizeof exe;
    if (_NSGetExecutablePath(exe, &esz) != 0) {
        fprintf(stderr, "hao: cannot find own path\n");
        return 126;
    }
    dev_t dev = 0;
    ino_t ino = 0;
    if (!self_vnode(apple, &dev, &ino, vpath, sizeof vpath)) {
        return refuse(exe, "%s: the kernel does not say which file this process runs; refusing to run", exe);
    }
    /* the re-exec's loop guard: this file, whatever path reaches it */
    snprintf(self, sizeof self, "%llu:%llu", (unsigned long long)dev, (unsigned long long)ino);
    const char *kpath = exe;
    for (char **a = apple; a && *a; a++)
        if (!strncmp(*a, "executable_path=", 16) && (*a)[16]) { kpath = *a + 16; break; }
    const char *stage = getenv("HAO_SELF");
    /* Programs that do not use ObjC (no libobjc/CoreFoundation/Foundation;
     * hao-embed marks their stub with __TEXT,__hao_noreexec) need no
     * tagged-pointer switch, and their re-exec would look to launchd like the
     * spawn of an xpcproxy-managed service. */
    unsigned long marker = 0;
    int noreexec = getsectiondata((const struct mach_header_64 *)_NSGetMachExecuteHeader(), "__TEXT",
                                  "__hao_noreexec", &marker) != NULL;
    /* 1: the exec passed the switch and libobjc took it: no re-exec. */
    int tags = plain_tags();
    bool setid = issetugid() || getuid() != geteuid() || getgid() != getegid();
    /* PID 1 does not re-exec: dyld's PID-1 bootstrap (Preboot, cryptex
     * graft) runs once, and launchd itself does not touch ObjC objects. */
    if (!pid1 && !noreexec && !setid && tags != 1) {
        if (!stage || strcmp(stage, self) != 0) {
            const char *target = names_vnode(kpath, dev, ino) ? kpath : names_vnode(vpath, dev, ino) ? vpath : NULL;
            int e = ENOENT;
            if (target) {
                setenv("HAO_SELF", self, 1);
                setenv(HAO_TAG_ENV, "YES", 1);
                extern char **environ;
                execve(target, argv, environ);
                e = errno;
            }
            /* exec refused (e.g. resource limits), or no path names this file any more: run with obfuscated tags */
            fprintf(stderr, "hao: %s: re-exec failed (%s); ObjC tagged pointers stay obfuscated, which translated "
                    "ObjC and Swift code does not handle\n", exe, strerror(e));
        } else if (tags == 0) {
            /* re-exec'd (or started with HAO_SELF naming this file), and libobjc still obfuscates */
            fprintf(stderr, "hao: %s: ObjC tagged pointers are still obfuscated after the re-exec with " HAO_TAG_ENV
                    ", which translated ObjC and Swift code does not handle\n", exe);
        }
    }
    unsetenv("HAO_SELF");
    unsetenv(HAO_TAG_ENV);
    hao_opts_init(getenv("HAO_FLAGS"));
    if (pid1) pid1_report();
    /* exe is the path the exec was given, made absolute. What it names now
     * need not be what the kernel started: load only this process's own file. */
    const struct mach_header_64 *mh = (const void *)_NSGetMachExecuteHeader();
    unsigned long size = 0;
    const void *bytes = getsectiondata(mh, "__HAO_MAIN", "__program", &size);
    char w[600], canonical[MAXPATHLEN];
    int fd = -1;
    hao_slice *sl;
    if (bytes) {
        const struct segment_command_64 *segment = getsegbyname("__HAO_MAIN");
        if (!segment || segment->initprot != VM_PROT_READ || segment->maxprot != VM_PROT_READ)
            return refuse(exe, "mapped main must be read-only and non-executable");
        const char *actual = vpath[0] ? vpath : exe;
        if (!realpath(actual, canonical) || !names_vnode(canonical, dev, ino))
            return refuse(exe, "cannot identify the mapped main executable");
        sl = hao_slice_mapped_main(bytes, size, dev, ino, w, sizeof w);
    } else {
        fd = open(exe, O_RDONLY | O_CLOEXEC);
        if (fd < 0) return refuse(exe, "open %s: %s", exe, strerror(errno));
        struct stat st;
        if (fstat(fd, &st) != 0 || st.st_dev != dev || st.st_ino != ino) {
            close(fd);
            return refuse(exe, "%s no longer names the file this process runs", exe);
        }
        sl = hao_slice_open(fd, w, sizeof w);
    }
    if (!sl || hao_libval_stub_bound(sl, w, sizeof w) != 0) {
        hao_slice_close(sl);
        if (fd >= 0) close(fd);
        return refuse(exe, "%s: %s", exe, w);
    }
    unsigned long marker_size = 0;
    const void *domain = getsectiondata(mh, "__TEXT", "__hao_arm_app", &marker_size);
    if (domain) {
        const char *why = NULL;
        if (!bytes && fcntl(fd, F_GETPATH, canonical) < 0 &&
            (!realpath(vpath[0] ? vpath : exe, canonical) || !names_vnode(canonical, dev, ino)))
            why = "cannot identify selected app executable";
        if (!why) {
            const char *end = strstr(canonical, ".app/Contents/");
            unsigned char digest[CC_SHA256_DIGEST_LENGTH];
            CC_SHA256(canonical, (CC_LONG)strlen(canonical), digest);
            if (!end || marker_size != sizeof digest || memcmp(domain, digest, sizeof digest))
                why = "selected ARM app executable moved from its prepared path";
            else {
                size_t len = (size_t)(end - canonical) + strlen(".app");
                memcpy(hao_app_domain_root, canonical, len);
                hao_app_domain_root[len] = 0;
                for (uint32_t i = 0; i < _dyld_image_count(); i++) {
                    if (_dyld_get_image_header(i) == (const struct mach_header *)mh) continue;
                    const char *name = _dyld_get_image_name(i);
                    char real[PATH_MAX];
                    if (name && realpath(name, real) && !strncmp(real, canonical, len) && real[len] == '/') {
                        why = "selected ARM app already contains a native mapped library";
                        break;
                    }
                }
            }
        }
        if (why) {
            hao_slice_close(sl);
            if (fd >= 0) close(fd);
            return refuse(exe, "%s", why);
        }
    }
    hao_guest_switches_for(&sl->sig);
    if (!bytes) hao_slice_hand(sl);
    return run_guest(exe, fd, bytes ? sl : NULL, bytes ? canonical : NULL, HAO_ENTRY_EMBEDDED, argc, argv, envp);
}

/* fd: the open main executable, checked by the caller; the loader takes it.
 * entry: which front end started the process (HAO_ENTRY_CLI, HAO_ENTRY_EMBEDDED). */
/* The CPU profile (docs/releases.md): libhao and translated code use SSSE3, SSE4.1, SSE4.2, POPCNT
 * and CMPXCHG16B (x86-64-v2), and 128-bit atomics rely on movdqa being single-copy atomic, which
 * Intel guarantees on CPUs that enumerate AVX. Rosetta enumerates no AVX; it runs the x86-64-v2
 * subset and is where the tests run, so AVX is required on Intel hardware only. */
static const char *cpu_profile_missing(void)
{
    unsigned a, b, c, d;
    if (!__get_cpuid(1, &a, &b, &c, &d)) return "CPUID leaf 1";
    if (!(d & bit_SSE2)) return "SSE2";
    if (!(c & bit_SSE3)) return "SSE3";
    if (!(c & bit_SSSE3)) return "SSSE3";
    if (!(c & bit_CMPXCHG16B)) return "CMPXCHG16B";
    if (!(c & bit_SSE41)) return "SSE4.1";
    if (!(c & bit_SSE42)) return "SSE4.2";
    if (!(c & bit_POPCNT)) return "POPCNT";
    int translated = 0;
    size_t n = sizeof translated;
    if (sysctlbyname("sysctl.proc_translated", &translated, &n, NULL, 0) != 0) translated = 0;
    if (!translated && !(c & bit_AVX)) return "AVX";
    return NULL;
}

/* Electron/CEF/Chromium apps emit runtime arm64 JIT code in V8, which hao refuses
 * to execute across the bridge. Detect Chromium-family app bundles (main app and
 * helper bundles) and add --js-flags=--jitless unless HAO_ELECTRON_ALLOW_JIT is set. */
static bool is_chromium_bundle_exe(const char *path)
{
    if (!path || !path[0]) return false;
    const char *slash = strrchr(path, '/');
    if (!slash || slash == path) return false;
    size_t dlen = (size_t)(slash - path);
    static const char *const rels[] = {
        "/../Frameworks/Electron Framework.framework/Electron Framework",
        "/../../../Electron Framework.framework/Electron Framework",
        "/../Frameworks/Chromium Embedded Framework.framework/Chromium Embedded Framework",
        "/../../../Chromium Embedded Framework.framework/Chromium Embedded Framework",
        "/../Frameworks/Google Chrome Framework.framework/Google Chrome Framework",
        "/../../../Google Chrome Framework.framework/Google Chrome Framework",
        "/../Frameworks/Chromium Framework.framework/Chromium Framework",
        "/../../../Chromium Framework.framework/Chromium Framework",
    };
    char probe[PATH_MAX];
    for (size_t i = 0; i < sizeof rels / sizeof *rels; i++) {
        size_t rlen = strlen(rels[i]);
        if (dlen + rlen >= sizeof probe) continue;
        memcpy(probe, path, dlen);
        memcpy(probe + dlen, rels[i], rlen + 1);
        if (access(probe, F_OK) == 0) return true;
    }
    return false;
}

static void maybe_inject_chromium_jitless(const char *path, int *argcp, char ***argvp)
{
    if (getenv("HAO_ELECTRON_ALLOW_JIT") != NULL) return;
    if (!argcp || !argvp || *argcp <= 0 || !*argvp) return;
    if (!is_chromium_bundle_exe(path)) return;

    int argc = *argcp;
    char **argv = *argvp;
    for (int i = 1; i < argc; i++) {
        if (!argv[i]) continue;
        size_t plen = 0;
        if (strncmp(argv[i], "--js-flags=", 11) == 0) plen = 11;
        else if (strncmp(argv[i], "-js-flags=", 10) == 0) plen = 10;
        if (!plen) continue;
        if (strstr(argv[i] + plen, "--jitless")) return;
        const char *pfx = (plen == 11) ? "--js-flags=--jitless " : "-js-flags=--jitless ";
        size_t flen = strlen(pfx) + strlen(argv[i] + plen) + 1;
        char *merged = malloc(flen);
        char **na = malloc((size_t)(argc + 1) * sizeof(char *));
        if (!merged || !na) { free(merged); free(na); return; }
        snprintf(merged, flen, "%s%s", pfx, argv[i] + plen);
        for (int j = 0; j < argc; j++) na[j] = (j == i) ? merged : argv[j];
        na[argc] = NULL;
        *argvp = na;
        *_NSGetArgc() = argc;
        *_NSGetArgv() = na;
        return;
    }

    char **na = malloc((size_t)(argc + 2) * sizeof(char *));
    if (!na) return;
    for (int j = 0; j < argc; j++) na[j] = argv[j];
    /* Single-dash form is accepted by Chromium's base::CommandLine (kSwitchPrefixes = {"--", "-"})
     * while avoiding false trips on packaged apps that reject "--js-flags" in process.argv. */
    na[argc] = (char *)"-js-flags=--jitless";
    na[argc + 1] = NULL;
    *argcp = argc + 1;
    *argvp = na;
    *_NSGetArgc() = argc + 1;
    *_NSGetArgv() = na;
}

static int run_guest(const char *path, int fd, hao_slice *mapped, const char *mapped_path, int entry, int argc, char **argv, char **envp)
{
    const char *missing = cpu_profile_missing();
    if (missing) {
        fprintf(stderr, "hao: this CPU lacks %s; hao needs an Intel CPU with AVX (Sandy Bridge or later)\n", missing);
        return 126;
    }
    maybe_inject_chromium_jitless(mapped_path ? mapped_path : path, &argc, &argv);
    hao_spawn_process_start();
    g_argc = argc; g_argv = argv; g_envp = envp;
    hao_opts_init(NULL);          /* the front end already took the snapshot */
    hao_verbose = hao_opt.verbose;
    char companion_error[512];
    bool companions_ready = hao_companions_init(companion_error, sizeof companion_error);
    if (companions_ready && (hao_companions_active() || hao_app_domain_root[0]) && !hao_native_bundles_init()) {
        snprintf(companion_error, sizeof companion_error, "selected app or declared companions require the pre-open identity hook");
        companions_ready = false;
    }
    if (!companions_ready) {
        hao_slice_close(mapped);
        if (fd >= 0) close(fd);
        return refuse(path, "%s", companion_error);
    }
    if (hao_opt.interp) hao_use_jit = 0;
    hao_fork_init();

    hao_install_fault_handler();
    hao_phase_begin();
    extern void hao_commpage_init(void);
    hao_commpage_init();
    if (hao_opt.watchdog) { signal(SIGALRM, watchdog); alarm(hao_opt.watchdog); }
    hao_defs_init();              /* definitions files (hao/defs.h): before the tables they add to are read */
    hao_bridge_init();            /* plan table, interface units, hao_bridge_stats */
    hao_phase("bridge");
    /* The code cache (translated code and the native-callable thunks) is
     * mapped before the guest runs, also for --interp: a sandbox the guest
     * applies later may deny dynamic code. Without it hao_use_jit drops to 0. */
    hao_jit_init();
    hao_phase("jit");
    /* images with Swift metadata are mapped with room for their island entries (macho.c) */
    hao_island_reserve = !hao_opt.no_swift_thunks && hao_have_thunks();
    /* generated thunk pairs: before the main image sets library validation */
    hao_thunks_init();
    hao_phase("thunks");

    /* Publish the resolver before loading: a native initializer can query a
     * just-mapped guest dependency before its application entry point runs. */
    void (*identity_lookup)(hao_identity_lookup_fn) =
        (void (*)(hao_identity_lookup_fn))dlsym(RTLD_DEFAULT, "hao_identity_set_image_lookup");
    if (identity_lookup) identity_lookup(hao_identity_guest_image);
    void (*identity_symbols)(hao_identity_symbol_fn) =
        (void (*)(hao_identity_symbol_fn))dlsym(RTLD_DEFAULT, "hao_identity_set_symbol_lookup");
    if (identity_symbols) identity_symbols(hao_identity_guest_symbol);
    void (*identity_list)(hao_identity_list_fn) =
        (void (*)(hao_identity_list_fn))dlsym(RTLD_DEFAULT, "hao_identity_set_image_list");
    if (identity_list) identity_list(hao_identity_guest_list);
    /* the method-table epoch at which message records recheck a method's types (objc.c msg_record); it
     * registers an image observer with the ObjC runtime, so here, before any guest thread or image */
    const uint64_t *(*identity_epoch)(void) = (const uint64_t *(*)(void))dlsym(RTLD_DEFAULT, "hao_identity_method_epoch");
    void (*identity_changed)(void) = (void (*)(void))dlsym(RTLD_DEFAULT, "hao_identity_methods_changed");
    if (identity_epoch && identity_changed) hao_objc_set_method_epoch(identity_epoch(), identity_changed);
    hao_tsan_init();
    /* the real path of the file being loaded: the kernel's path for this
     * descriptor, not a second resolution of PATH (the loader closes fd) */
    char err[512], real[MAXPATHLEN];
    if (mapped_path) snprintf(real, sizeof real, "%s", mapped_path);
    else if (fcntl(fd, F_GETPATH, real) != 0) {
        struct stat st;
        if (fstat(fd, &st) || !realpath(path, real) || !names_vnode(real, st.st_dev, st.st_ino)) {
            close(fd);
            return refuse(path, "cannot identify the opened main executable");
        }
    }
    /* dyld resolves install names from the image file, including when the
     * invocation uses a symlink. Keep that spelling for _NSGetExecutablePath. */
    hao_image *img = hao_load_main_image(real, fd, mapped, entry, err, sizeof err);
    if (!img) return refuse(path, "%s", err);
    hao_phase("load");
    /* PATH is absolute and unresolved, as dyld presents the main executable */
    extern char hao_guest_exec_path[1024], hao_guest_image_path[1024];
    snprintf(hao_guest_exec_path, sizeof hao_guest_exec_path, "%s", path);
    snprintf(hao_guest_image_path, sizeof hao_guest_image_path, "%s", real);
    /* native lookups on the main executable's header fall back to the guest's
     * mapped image (src/process_identity.c, linked by hao and hao-stub) */
    void (*identity_image)(const void *) = (void (*)(const void *))dlsym(RTLD_DEFAULT, "hao_identity_image");
    if (identity_image) identity_image((const void *)(uintptr_t)img->base);
    /* os_log records whose dso is a guest image are composed in process (src/oslog.c) */
    void (*oslog_hook)(int (*)(const void *), int (*)(const void *, size_t)) =
        (void (*)(int (*)(const void *), int (*)(const void *, size_t)))dlsym(RTLD_DEFAULT, "hao_identity_oslog_hook");
    if (oslog_hook) oslog_hook(oslog_is_guest, oslog_immutable);
    if (!hao_companions_active() && !hao_app_domain_root[0]) hao_native_bundles_init();
    if (hao_verbose)
        fprintf(stderr, "hao: loaded %s at %#llx (slide %#llx): %llu rebases, %llu binds, %llu auth, %llu unresolved\n",
                path, (unsigned long long)img->base, (unsigned long long)img->slide, (unsigned long long)img->n_rebase,
                (unsigned long long)img->n_bind, (unsigned long long)img->n_auth, (unsigned long long)img->n_unresolved);
    if (hao_verbose) {
        static const char *const lv[] = {"undecided", "off", "on (kernel)"};
        int m = hao_libval_mode();
        fprintf(stderr, "hao: library validation %s (%s)\n", lv[m >= 0 && m <= 2 ? m : 0], hao_libval_reason());
    }
    if (!img->entry) { fprintf(stderr, "hao: %s has no LC_MAIN entry point\n", path); return 126; }

    /* getprogname is the basename of argv[0], as libc's startup made it for
     * this argv; an empty argv (argc 0, argv[0] NULL) is legal: name the
     * process after the file. Not setprogname(), which also renames the
     * process in the kernel (KERN_PROCNAME): natively that name stays the
     * file's own. */
    const char *name = argc > 0 && argv[0] ? argv[0] : path;
    *_NSGetProgname() = (char *)(strrchr(name, '/') ? strrchr(name, '/') + 1 : name);
    hao_aot_use_init();
    if (hao_opt.stats) { atexit(print_stats); extern void hao_nx_stats_atexit(void); hao_nx_stats_atexit(); }

    static char exe_path[1100];
    snprintf(exe_path, sizeof exe_path, "executable_path=%s", path);
    g_apple[0] = exe_path;

    /* guest dylibs bottom-up, then the main executable */
    hao_phase("bound");
    if (!hao_run_initializers()) {
        fprintf(stderr, "hao: native dependency changed during guest initialization\n");
        return 126;
    }
    hao_phase("main");
    uint64_t args[4] = {(uint64_t)argc, (uint64_t)(uintptr_t)argv, (uint64_t)(uintptr_t)envp, (uint64_t)(uintptr_t)g_apple};
    uint64_t rc = hao_call_guest(hao_current(), img->entry, args, 4);
    exit((int)rc);
}
