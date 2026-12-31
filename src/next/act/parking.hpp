// src/next/act/parking.hpp - conversations taken off the card whole, their caches and running states, and put back when a
// prompt goes on from them: a shelf in RAM, and one on disk that outlives the process.
//
// Threads: the caller's; the disk's writer is core::ConversationStore's own.
#pragma once

#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/conversation_memory.hpp"
#include "basalt/core/conversation_store.hpp"
#include "next/act/checkpoints.hpp"
#include "next/act/engine.hpp"
#include "next/data/parking.hpp"

#include <memory>
#include <string>

namespace basalt::next {

class Parking {
public:
    /// `pack`: the model file, whose bytes name what the disk holds.
    Parking(Engine& engine, const ParkingRules& rules, const std::string& pack);

    /// The longest start of a prompt on a shelf.
    struct Found {
        int64_t tokens = 0;
        bool on_disk = false;
    };
    Found find(const Text& prompt) const;
    /// Takes what find() found off its shelf; null when it could not be read.
    std::unique_ptr<core::SavedConversation> take(const Text& prompt, const Found& found);
    /// Puts it on the card; its last position, or 0 when it does not fit this start: the caches then hold nothing of worth.
    int64_t put_back(core::SavedConversation& in, Text& live, Checkpoints& checkpoints);

    /// The live conversation into `copy`, while another one has the card for a while: all of it with its checkpoints where
    /// there is none yet, else the rows since: its pictures and checkpoints have to be those of the first time. False when the
    /// RAM has no room, and the copy stays as it was.
    bool lift(const Text& live, const Checkpoints& checkpoints, std::unique_ptr<core::SavedConversation>& copy);
    /// The rows and the state of one of these on the card again; its position, 0 when it is of another form. `shrink`: the
    /// caches give back what they hold past it.
    int64_t restore(const core::SavedConversation& in, bool shrink);
    /// Its checkpoints in place of those there are.
    void bring_checkpoints(const core::SavedConversation& in, Checkpoints& checkpoints) const;

    /// The live conversation onto a shelf, for a request that goes on from its first `kept` tokens or not at all; `beside`:
    /// the bytes in RAM of the one that comes for it.
    void park(const Text& live, const Checkpoints& checkpoints, int64_t kept, uint64_t beside);
    /// What the end of the process would lose goes to disk.
    void write_out(const Text* live, const Checkpoints& checkpoints);
    /// The same, and the shelf in RAM too; returns once all is written.
    void close(const Text* live, const Checkpoints& checkpoints);
    bool on_disk() const { return disk_.enabled(); }
    /// RAM is short: the shelf there is given up.
    void shed();

private:
    Leaving leaving(const core::SavedConversation& c, int64_t kept) const;
    bool admitted(uint64_t bytes, int64_t tokens);
    void copy_whole(const Checkpoints& checkpoints, const std::vector<CacheRows>& rows, core::SavedConversation& to);
    void copy_out(const std::vector<CacheRows>& rows, core::SavedConversation& to);
    bool to_disk(core::SavedConversation&& c);
    void spill();
    void tell(int64_t restored = -1, double ms = 0) const;

    Engine& engine_;
    ParkingRules rules_;
    core::ConversationCache ram_;
    core::ConversationStore disk_;
    core::RefusalEpisodes refusals_;
};

}  // namespace basalt::next
