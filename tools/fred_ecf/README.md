# FRED ECF decoder bridge

`ecf_codec.cpp` and `ecf_codec.h` are from [Prophesee's hdf5_ecf](https://github.com/prophesee-ai/hdf5_ecf/tree/8735ce7161a637cacc5f0affef48129a13ca5a3f). Their original headers and Apache-2.0 [LICENSE](LICENSE) are retained. `ecf_codec_export.h` provides the visibility macro and `ecf_decode_c.cpp` provides the small C ABI used by the Python converter. No compiled binary or HDF5 plugin is distributed.

Build on Linux, from the repository root:

```bash
c++ -std=c++17 -O2 -fPIC -shared tools/fred_ecf/ecf_codec.cpp \
    tools/fred_ecf/ecf_decode_c.cpp -o tools/fred_ecf/libecf_decode.so
```

This is used only to read the official FRED downloads. Already converted NPZ clips, training, and evaluation do not need this library.
