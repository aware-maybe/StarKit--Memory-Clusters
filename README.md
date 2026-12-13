# StarKit Memory Clusters

A SillyTavern extension that builds a lorebook of memories for each character, automatically, as you chat. Every entry belongs to one character and holds only something that character experienced, witnessed, or was told. A character who left the room doesn't learn what was said after they left, a secret whispered to one character stays with that character, and a lie is stored as "was told", never as fact.

## How it works

After a set number of replies, the extension sends the new messages to a "memory model" (any LLM you choose) together with the cast list and what each character already knows. The model replies with new memories, each tagged with the character it belongs to. These are written to a lorebook as separate World Info entries, named like `🧠 Alice: Bob told Alice the vault was empty`.

Every character card in the chat (or every member of a group chat) gets its own memories. Named side characters (NPCs) can be tracked too, and so can your persona if you want.

There are two ways the memories get back into the prompt.

**Vector recall (default).** Every memory is embedded. Right before a character speaks, that character's memories are ranked against the last few messages, and the most relevant ones, plus the newest few, are injected into the prompt in story order. Side characters who were mentioned in the recent messages get their own short block. Only the speaking character's memories are used, so in a group chat each member recalls only their own past. In this mode the lorebook entries are switched off for World Info, so nothing is injected twice; you can still read and edit them in the World Info editor.

**Keyword activation.** SillyTavern's World Info activates the entries by keyword, as with any lorebook. Card characters' entries carry a character filter, so only the character who is speaking can activate their own memories. Side characters' entries activate when their name is mentioned. You can also mark the entries for SillyTavern's own Vector Storage extension.

You can switch between the two at any time; existing entries are updated to match.

## Keeping memories in step with the chat

Each batch of messages that has been read is remembered by a fingerprint of its messages. If you edit, swipe, or delete a message that was already read, the memories from that batch are removed and those messages are read again. After a deletion the other batches are found again at their new positions, so only the affected part is redone. By default the newest reply is held back and only read once the next reply arrives, so swiping the latest reply usually needs no rollback at all.

Branching a chat copies its lorebook, so the branch and the original each keep their own memories from that point on.

When a character collects many memories, the oldest ones can be merged into fewer, denser entries. A merged entry keeps a record of the memories it came from, so if a rollback reaches one of them, the merged entry is taken apart and the surviving originals come back.

## Installation

In SillyTavern, open Extensions, choose "Install extension", and paste this repository's URL:

```
https://github.com/aware-maybe/StarKit--Memory-Clusters
```

The settings appear under Extensions as **Memory Clusters**.

## Settings

**Update frequency.** These follow the approach of [Summaryception](https://github.com/Lodactio/Extension-Summaryception). "Update every N replies" sets how many new character replies wait before an update runs. "Hold back the newest replies" leaves the latest N replies unread so swipes don't trigger rollbacks. "Replies per request" sets how many replies go to the memory model in one request. Updates always wait until SillyTavern has finished generating, and "Delay after a reply" adds extra time on top. When you open an old chat with many unread replies you are asked whether to read them all, skip the history and start from here, or decide later.

**Characters.** Whether to track named side characters and your persona, and how many existing memories per character are shown to the memory model so it doesn't repeat itself.

**Lorebook.** By default each chat gets its own lorebook, named with a prefix you can change and bound to the chat as its chat lorebook. You can instead use one shared lorebook. If a chat already has a chat lorebook, memories are added to it. You can also set the entry text template, World Info position, depth, role and order, and the merge threshold.

**Vectorization.** Four embedding sources are available. "SillyTavern local (Transformers)" runs on the SillyTavern server with no setup; the model downloads on first use. "SillyTavern Vector Storage's source" uses whatever source, model and key you set up in SillyTavern's Vector Storage extension (OpenAI, Cohere, Ollama, llama.cpp, and the others it supports, except the ones that embed in the browser). "Ollama" and "OpenAI-compatible" call an embedding endpoint directly; their vectors are cached in the browser so each memory is only embedded once, and again only if its text changes. You also set how many memories are recalled, the minimum similarity, how many recent messages form the search query, how many of the newest memories are always included, and where the block is injected.

**Memory model connection.** The same four options as Summaryception, using its connection code: the main API (your current connection), a saved Connection Profile, Ollama, or any OpenAI-compatible endpoint. Failed requests are retried with backoff, and a request timeout stops a model that hangs. Using a separate, cheaper model here keeps memory updates from slowing your main chat. "Test memory model" checks that the model answers with the expected JSON.

**Prompts.** The system prompt, the extraction prompt and the merge prompt can all be edited and reset. The extraction prompt's reply has to be JSON in the shape the default prompt asks for.

## Panel and commands

The panel shows which lorebook the chat uses, how many messages have been read, how many replies are waiting, and every memory grouped by character, with an icon for how it was learned (experienced, witnessed, told) and a button to delete it. "Preview recall" shows exactly what the current character would recall right now. "Rebuild" deletes this chat's memories and reads the whole chat again.

Slash commands:

`/memories-update` reads all unread messages now, including the held-back ones.
`/memories-recall` returns what the current character would recall right now.
`/memories-pause` pauses or resumes automatic updates.

## Notes

Group chats work: each member is tracked separately, and recall follows whichever member is speaking.

The quality of the memories depends on the memory model. A model that follows instructions and produces clean JSON works best. If the model's reply can't be parsed, the batch is skipped and tried again on the next update.

The extension needs a recent SillyTavern (2025 or later) for Connection Profiles and the current extension APIs.

## License

AGPL-3.0. The connection handling (`connectionutil.js`) is adapted from [Summaryception](https://github.com/Lodactio/Extension-Summaryception) by Lodactio, which is licensed under AGPL-3.0, and the pacing, retry and timeout logic follows its design.
