#include "engine/GreedySampler.hpp"

#include "backend/cpu/CPUVectorOps.hpp"
#include "profiling/ScopedProfile.hpp"

int GreedySampler::sample(Span<const int32_t> logits)
{
    ScopedProfile profile(ProfileOp::Argmax);
    return CPUVectorOps::argmax(logits);
}
