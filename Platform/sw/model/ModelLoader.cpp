#include "model/ModelLoader.hpp"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/Types.hpp"
#include "hal/CacheOps.hpp"

namespace
{

constexpr uint32_t LMDL_MAGIC = 0x4C444D4Cu;
constexpr uint32_t LMDL_VERSION = 1u;
constexpr size_t LMDL_HEADER_BYTES = 32u;
constexpr uint32_t LQI8_MAGIC = 0x3849514Cu;
constexpr uint32_t LQI8_VERSION_V4 = 4u;
constexpr uint32_t LQI8_VERSION_V5 = 5u;
constexpr uint32_t LQI8_END_MARKER = 0x454E4421u;
constexpr int32_t MAX_MODEL_DIM = 1 << 18;
constexpr int32_t MAX_MATRIX_COLS = 16384;
constexpr size_t SILU_LUT_SIZE = 256u;
constexpr size_t SILU_LUT_SIZE_V5 = 257u;

void failLoad(const char* reason)
{
    printf("Llama2 error: %s\n", reason);
    fflush(stdout);
    exit(EXIT_FAILURE);
}

// Reads the LQI8 v4/v5 payload using Span slicing and 16-byte alignment checks.
class BlobReader
{
public:
    explicit BlobReader(Span<const uint8_t> blobData) : data(blobData), offset(0) {}

    Span<const uint8_t> take(size_t size)
    {
        if (size > this->remaining())
        {
            failLoad("truncated model asset");
        }
        Span<const uint8_t> slice = this->data.subspan(this->offset, size);
        this->offset += size;
        return slice;
    }

    void align()
    {
        const size_t pad = (DMA_ALIGNMENT - (this->offset & (DMA_ALIGNMENT - 1u))) & (DMA_ALIGNMENT - 1u);
        this->take(pad);
    }

    size_t remaining() const { return this->data.size() - this->offset; }

    int32_t readI32()
    {
        int32_t value = 0;
        memcpy(&value, this->take(sizeof(int32_t)).data(), sizeof(int32_t));
        return value;
    }

    int readDimension()
    {
        const int32_t value = this->readI32();
        if (value <= 0 || value > MAX_MODEL_DIM)
        {
            failLoad("invalid model dimension");
        }
        return static_cast<int>(value);
    }

    template <typename T> Span<const T> readArray(size_t count)
    {
        if (count > static_cast<size_t>(INT_MAX) / sizeof(T))
        {
            failLoad("model dimensions too large");
        }
        this->align();
        const Span<const uint8_t> bytes = this->take(count * sizeof(T));
        return Span<const T>(reinterpret_cast<const T*>(bytes.data()), count);
    }

    Requant readRequant() { return this->readArray<Requant>(1u)[0]; }

    NormWeights readNorm(int size)
    {
        NormWeights norm;
        norm.rq = this->readArray<Requant>(static_cast<size_t>(size));
        return norm;
    }

    QuantMatrix readMatrix(int inCols, int outRows)
    {
        QuantMatrix m;
        m.rows = this->readI32();
        m.cols = this->readI32();
        m.wbits = this->readI32();
        m.gshift = this->readI32();
        m.recordBytes = this->readI32();

        const int expectedCols = (inCols + 31) & ~31;
        const bool validBits = (m.wbits == 8 || m.wbits == 6 || m.wbits == 4);
        const bool validGroup = (m.wbits != 4) || (m.gshift >= 5 && m.gshift <= 7);
        const int expectedRecBytes = 16 + m.scaleBytes() + m.weightBytes();

        if (m.rows != outRows || m.cols != expectedCols || !validBits || !validGroup || m.cols > MAX_MATRIX_COLS ||
            m.recordBytes != expectedRecBytes)
        {
            failLoad("invalid weight matrix");
        }

        const size_t totalBytes = static_cast<size_t>(m.rows) * static_cast<size_t>(m.recordBytes);
        m.data = this->readArray<uint8_t>(totalBytes);
        return m;
    }

private:
    Span<const uint8_t> data;
    size_t offset;
};

} // namespace

bool ModelLoader::openImage(Span<const uint8_t> region, ModelImage& out)
{
    if (region.size() < LMDL_HEADER_BYTES)
    {
        printf("[MODEL] no model in DDR; upload one with make run\n");
        return false;
    }

    // The CPU D-cache valid/dirty arrays are non-resetting DistributedRAM, so
    // a CPU-only reset followed by a JTAG-AXI model upload can leave stale lines
    // from a previous model in the cache. Invalidate the header and payload
    // before reading from DDR.
    CacheOps::invalidateRange(region.data(), LMDL_HEADER_BYTES);

    uint32_t header[4] = {};
    memcpy(header, region.data(), sizeof(header));
    if (header[0] != LMDL_MAGIC || header[1] != LMDL_VERSION)
    {
        printf("[MODEL] no model in DDR; upload one with make run\n");
        return false;
    }

    const size_t payloadSize = header[2];
    if ((payloadSize % 4u) != 0u || payloadSize > region.size() - LMDL_HEADER_BYTES)
    {
        printf("[MODEL] invalid model size %u\n", static_cast<unsigned>(payloadSize));
        return false;
    }

    const Span<const uint8_t> payload = region.subspan(LMDL_HEADER_BYTES, payloadSize);
    CacheOps::invalidateRange(payload.data(), payloadSize);
    const size_t wordCount = payloadSize / sizeof(uint32_t);
    uint32_t sum = 0;
    if ((reinterpret_cast<uintptr_t>(payload.data()) % sizeof(uint32_t)) == 0u)
    {
        const Span<const uint32_t> words(reinterpret_cast<const uint32_t*>(payload.data()), wordCount);
        for (size_t i = 0; i < words.size(); ++i)
        {
            sum += words[i];
        }
    }
    else
    {
        for (size_t i = 0; i < wordCount; ++i)
        {
            uint32_t word = 0;
            memcpy(&word, payload.subspan(i * sizeof(uint32_t), sizeof(uint32_t)).data(), sizeof(uint32_t));
            sum += word;
        }
    }

    if (sum != header[3])
    {
        printf("[MODEL] checksum mismatch (%08x != %08x); upload the model again\n", static_cast<unsigned>(sum),
               static_cast<unsigned>(header[3]));
        return false;
    }

    memcpy(out.name, region.subspan(16u, 16u).data(), 16u);
    out.name[16] = '\0';
    out.payload = payload;
    printf("[MODEL] %s, %u bytes, checksum ok\n", out.name, static_cast<unsigned>(payloadSize));
    return true;
}

void ModelLoader::load(Span<const uint8_t> payload, ModelConfig& config, ModelWeights& weights)
{
    if ((reinterpret_cast<uintptr_t>(payload.data()) % DMA_ALIGNMENT) != 0u)
    {
        failLoad("unaligned model asset");
    }

    BlobReader reader(payload);
    const uint32_t magic = static_cast<uint32_t>(reader.readI32());
    const uint32_t version = static_cast<uint32_t>(reader.readI32());
    if (magic != LQI8_MAGIC || (version != LQI8_VERSION_V4 && version != LQI8_VERSION_V5))
    {
        failLoad("expected an LQI8 v4 or v5 model");
    }

    config.dim = reader.readDimension();
    config.hiddenDim = reader.readDimension();
    config.numLayers = reader.readDimension();
    config.numHeads = reader.readDimension();
    config.numKvHeads = reader.readDimension();
    config.vocabSize = reader.readDimension();
    config.seqLen = reader.readDimension();

    if (version == LQI8_VERSION_V5)
    {
        config.bosTokenId = static_cast<int>(reader.readI32());
        config.eosTokenId = static_cast<int>(reader.readI32());
        config.altEosTokenId = static_cast<int>(reader.readI32());
        config.highDynamicRange = true;
    }
    else
    {
        config.bosTokenId = TOKEN_BOS;
        config.eosTokenId = TOKEN_EOS;
        config.altEosTokenId = -1;
        config.highDynamicRange = false;
    }

    const bool validBos = (config.bosTokenId == -1) || (config.bosTokenId >= 0 && config.bosTokenId < config.vocabSize);
    const bool validEos = (config.eosTokenId >= 0 && config.eosTokenId < config.vocabSize);
    const bool validAltEos =
        (config.altEosTokenId == -1) || (config.altEosTokenId >= 0 && config.altEosTokenId < config.vocabSize);

    if (!validBos || !validEos || !validAltEos || (config.dim % 32) != 0 || (config.hiddenDim % 4) != 0 ||
        (config.dim % config.numHeads) != 0 || (config.numHeads % config.numKvHeads) != 0 ||
        (config.headSize() % 2) != 0)
    {
        failLoad("invalid model dimensions");
    }

    if (reader.readI32() != NORM_FRAC_BITS || reader.readI32() != PROB_FRAC_BITS)
    {
        failLoad("model built for different fixed-point formats");
    }
    config.normEps = reader.readI32();

    const int softmaxSize = reader.readDimension();
    weights.softmax.exp = reader.readArray<int32_t>(static_cast<size_t>(softmaxSize));

    const int ropeStride = (config.headSize() * 2 + 15) / 16 * 8;
    const Span<const int16_t> ropeData =
        reader.readArray<int16_t>(static_cast<size_t>(config.seqLen) * static_cast<size_t>(ropeStride));
    weights.rope = MatrixView<const int16_t>(ropeData.data(), static_cast<size_t>(config.seqLen),
                                             static_cast<size_t>(config.headSize()), static_cast<size_t>(ropeStride));

    const Span<const int8_t> tokenData =
        reader.readArray<int8_t>(static_cast<size_t>(config.vocabSize) * static_cast<size_t>(config.dim));
    weights.tokenTable = MatrixView<const int8_t>(tokenData.data(), static_cast<size_t>(config.vocabSize),
                                                  static_cast<size_t>(config.dim));
    weights.tokenRq = reader.readArray<Requant>(static_cast<size_t>(config.vocabSize));

    const int kvDim = config.kvDim();
    if (!weights.layers.resize(static_cast<size_t>(config.numLayers)))
    {
        failLoad("out of memory allocating layer weights");
    }

    for (int l = 0; l < config.numLayers; ++l)
    {
        LayerWeights& layer = weights.layers[static_cast<size_t>(l)];
        layer.rmsAtt = reader.readNorm(config.dim);
        layer.wq = reader.readMatrix(config.dim, config.dim);
        layer.wk = reader.readMatrix(config.dim, kvDim);
        layer.wv = reader.readMatrix(config.dim, kvDim);

        const Span<const Requant> attnRq = reader.readArray<Requant>(4u);
        layer.ropeQ = attnRq[0];
        layer.ropeK = attnRq[1];
        layer.scoreRq = attnRq[2];
        layer.attendRq = attnRq[3];

        layer.wo = reader.readMatrix(config.dim, config.dim);
        layer.rmsFfn = reader.readNorm(config.dim);
        layer.w1 = reader.readMatrix(config.dim, config.hiddenDim);
        layer.w3 = reader.readMatrix(config.dim, config.hiddenDim);
        const size_t siluLutSize = config.highDynamicRange ? SILU_LUT_SIZE_V5 : SILU_LUT_SIZE;
        layer.silu = reader.readArray<int16_t>(siluLutSize);
        layer.swigluRq = reader.readRequant();
        layer.w2 = reader.readMatrix(config.hiddenDim, config.dim);
    }

    weights.rmsFinal = reader.readNorm(config.dim);
    weights.wcls = reader.readMatrix(config.dim, config.vocabSize);

    reader.align();
    if (static_cast<uint32_t>(reader.readI32()) != LQI8_END_MARKER)
    {
        failLoad("corrupt model asset");
    }
    reader.align();
    if (reader.remaining() != 0u)
    {
        failLoad("corrupt model asset");
    }
}
