#pragma once

// ============================================================================
// SequenceState
// ============================================================================
// Per-sequence generation cursor and lifecycle metadata.
struct SequenceState
{
    int seqId = -1;
    int currentPos = 0;
    int maxSeqLen = 0;
    bool finished = false;

    void reset(int id, int maxLen)
    {
        this->seqId = id;
        this->currentPos = 0;
        this->maxSeqLen = maxLen;
        this->finished = false;
    }

    void advance(int n)
    {
        this->currentPos += n;
    }
};
