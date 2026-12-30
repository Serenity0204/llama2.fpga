#include "engine/GreedySampler.hpp"

#include "backend/CPUKernels.hpp"
#include "profiling/ScopedProfile.hpp"

int GreedySampler::sample(Span<const int32_t> logits) const
{
    ScopedProfile profile(ProfileOp::Argmax);
    return cpuArgmax(logits);
}
