// src/models/mistral5/next/data/streams.hpp - the card's streams and events by name.
#pragma once

namespace basalt::mistral5 {

/// Windows and reads run on kMain. Beside them: the staged copies (urgent), the VRAM tier's fills, a read's rows in and
/// out of the card and its layers of experts.
enum Stream { kMain, kStage, kFills, kRowsIn, kRowsOut, kExpertsIn, kStreamCount };

/// A read's rows, and a picture's layers, take turns in two places on the card: in it (kRowsIn), computed on (kComputed). The
/// experts of a read's layer are copied in parts with an event each, from kPart0 on.
enum Event {
    kStageFork, kStageJoin, kLogOut, kFilled, kRowsIn0, kRowsIn1, kRowsOut0, kRowsOut1, kComputed0, kComputed1, kPassDone, kPart0
};

}  // namespace basalt::mistral5
