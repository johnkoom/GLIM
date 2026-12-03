#include <stdint.h>
#include "glim.h"

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

EXPORT GlimBits get_glim(uint32_t cp) {
    return glim_encode(cp);
}
