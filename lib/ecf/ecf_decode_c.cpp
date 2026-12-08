// C ABI for the Prophesee ECF codec bundled alongside this file (Apache-2.0; see LICENSE).
// Upstream: https://github.com/prophesee-ai/hdf5_ecf/tree/8735ce7161a637cacc5f0affef48129a13ca5a3f
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include "ecf_codec.h"

extern "C" {

std::uint64_t ecf_event_struct_size() {
    return sizeof(ECF::EventCD);
}

std::uint64_t ecf_num_events(const std::uint8_t *src, std::size_t src_size) {
    if (src == nullptr || src_size < sizeof(std::uint32_t)) return 0;
    std::uint32_t header = 0;
    std::memcpy(&header, src, sizeof(header));
    return static_cast<std::uint64_t>(header >> 2);
}

// Returns decoded event count. A negative result is an error code.
std::int64_t ecf_decode_chunk(const std::uint8_t *src, std::size_t src_size,
                              ECF::EventCD *dst, std::size_t dst_capacity) {
    if (src == nullptr || dst == nullptr || src_size < sizeof(std::uint32_t)) return -1;
    const std::uint64_t count = ecf_num_events(src, src_size);
    if (count == 0 || count > dst_capacity || count > 65535) return -2;
    try {
        ECF::Decoder decoder;
        const std::size_t decoded_bytes = decoder(src, src + src_size, dst);
        if (decoded_bytes != count * sizeof(ECF::EventCD)) return -3;
        return static_cast<std::int64_t>(count);
    } catch (const std::exception &) {
        return -4;
    } catch (...) {
        return -5;
    }
}

}
