#pragma once
#if defined(__GNUC__) && __GNUC__ >= 4
#define ECF_CODEC_EXPORT __attribute__((visibility("default")))
#else
#define ECF_CODEC_EXPORT
#endif
