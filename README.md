# Starkit Memory Clusters

A SillyTavern extension that builds a lorebook of memories for each character, automatically, as you chat. Every entry belongs to one character and holds only something that character experienced, witnessed, or was told. A character who left the room doesn't learn what was said after they left, a secret whispered to one character stays with that character, and a lie is stored as "was told", never as fact.

## How it works

After a set number of replies, the extension sends the new messages to a "memory model" (any LLM you choose) together with the cast list and what each character already knows. The model replies with new memories, each tagged with the character it belongs to. These are written to a lorebook as separate World Info entries, named like `🧠 Alice: Bob told Alice the vault was empty`.

Every character card in the chat (or every member of a group chat) gets its own memories. Named side characters (NPCs) can be tracked too, and so can your persona if you want.

There are three ways the memories get back into the prompt.

**Vector recall (default).** Every memory is embedded. Right before a character speaks, that character's memories are ranked against the last few messages, and the most relevant ones, plus the newest few, are injected into the prompt in story order. Side characters who were mentioned in the recent messages get their own short block. Only the speaking character's memories are used, so in a group chat each member recalls only their own past. In this mode the lorebook entries are switched off for World Info, so nothing is injected twice; you can still read and edit them in the World Info editor.

**Smart recall (no embeddings).** Every memory is scored against the last few messages using only text and the extra details the memory model writes with each memory: its importance (1 to 10), its storyline, the people, places and things it involves (with nicknames and aliases), and search words including synonyms. The score combines five parts, each with a weight you can change: word match (BM25, the classic search-engine ranking), names in the scene (matched by name or alias, with rare names counting more and the character's own name not counting), whether the memory's storyline is active in the latest messages, importance, and recency. It runs in the browser in a few milliseconds and needs no embedding model, no server and no extra requests when a character replies. Like vector recall, it keeps the lorebook entries switched off for World Info.

**Keyword activation.** SillyTavern's World Info activates the entries by keyword, as with any lorebook. Card characters' entries carry a character filter, so only the character who is speaking can activate their own memories. Side characters' entries activate when their name is mentioned. You can also mark the entries for SillyTavern's own Vector Storage extension.

You can switch between the three at any time; existing entries are updated to match.

In vector and smart recall, the newest few memories are always included, and so are a character's most important ones (rated 9 or 10 by default), so a character never forgets a betrayal or a deep secret just because nobody mentioned it this turn.

## Overviews and storylines

Each character can keep a short overview of everything they know: the important facts, relationships, promises, secrets and open situations. It's sent with every recall, so the character keeps the big picture even when the search misses something, and in keyword mode it becomes an always-on World Info entry. The overview is first written once a character has 8 memories and rewritten after every 12 new ones (both adjustable); each rewrite takes one request to the memory model. If memories are undone or deleted, the overview is dropped and written again at the next update, so it never keeps a fact that's gone (an overview you edited yourself is kept instead).

Each memory also belongs to a storyline, such as "the vault heist" or "Alice and Bob's rivalry". The memory model is shown the storylines already in use and reuses their names. After each batch it says which storylines are active, and smart recall gives a bonus to memories from those storylines. The active storylines are shown in the status box at the top of the panel.

The Storylines section of the panel lists every storyline in the order it first comes up, with how many memories it has, which characters remember it, and whether it is active.

**Regroup with AI.** While a chat is being read, storyline names are chosen a batch at a time, so the same plot can end up under two names, or a vague name can collect unrelated events. "Regroup with AI" sends every memory, in story order, to the memory model and puts each one into a storyline: it keeps names that fit, merges names that are the same plot, and renames vague ones. It takes one request per 60 memories (adjustable), and the confirmation tells you how many requests before anything is sent. You can use it at any time once the chat has memories, even while replies are still waiting to be read (the confirmation says how many; their memories get storylines when they are read, from the names in use then). After "Rebuild" (or after reading a long backlog) the extension offers to do it straight away; you can turn that offer off. Storylines you set by hand are kept unless you untick that in the confirmation, and storylines you added are offered to the model, with their descriptions, unless you untick that. Each batch's active storylines are updated to the new names. If any request fails or the reply can't be read, nothing is changed.

**Rebuilding and resetting storylines.** "Rebuild from scratch" clears every storyline and has the memory model sort all memories again without seeing the current names, so it isn't steered by a grouping that went wrong. Storylines you set by hand are replaced too, and all storyline summaries are deleted; storylines you added are still offered unless you untick that. It takes the same number of requests as a regroup, and if any request fails nothing is changed. "Reset" takes every memory out of its storyline, deletes all summaries and clears which storylines are active, with no request to the memory model; the memories themselves are kept. You can keep the storylines you added, empty, or untick that to remove them as well. Both ask before doing anything and can't be undone.

**Adding and removing storylines.** "Add a storyline" lets you name one yourself, with an optional description of what it's about. It is listed straight away, even with no memories in it, it is offered when you assign storylines by hand and in the editor, the memory model is told about it when reading new messages, and regrouping offers it with its description so the model knows what belongs there. You can add or change a description on any storyline with its "Edit" button. "Remove" on a storyline takes its memories out of it (asking first if it has any), and deletes its summary and description.

**Storyline summaries.** Open a storyline and use "Write summary" for a chronological summary of it: what happened, in order, who knows what when it matters, and where it stands now. It is written from every character's memories of that storyline, in story order, and takes one request (for very long storylines the 150 most important memories are used). You can also write or correct a summary yourself with "Edit" (or "Write it yourself" when there is none): save with the button or Ctrl+Enter, cancel with Escape, and leave the text empty to delete it. A summary you wrote or edited is marked as yours, and "Update summary" asks before replacing it. Summaries are saved with the chat. When the storyline's memories change, the summary is marked out of date until you update it. You can copy a summary, rename a storyline, or merge it into another by renaming it to that name. Summaries are for you to read and are not sent to the characters, because a summary built from everyone's memories would tell each character what only the others know.

**Assigning storylines by hand.** "Select" in the memory list adds a checkbox to every memory, across all characters. Tick the ones you want (or filter the list to a storyline and use "select all shown"; to take a run of memories, tick the first and hold Shift while ticking the last, or press "Select range" and tap the first and then the last), then type or pick a storyline and press "Assign", or "Remove" to take them out of their storyline. A name typed in a different case joins the existing storyline. Storylines set this way, in the editor, or on a memory you add are marked as yours and are kept when you regroup. "Show memories" on a storyline, or the storyline dropdown above the list, filters the list to that storyline; while filtering or selecting, the move arrows are hidden.

## In-story dates

Any memory can carry an in-story date, written however your story keeps time: "Day 3, evening", "12 Frostmoon 1203", "the night of the ball". The date is sent to the model in front of the memory, as `[Day 3, evening] Gorin hid the key…`, in recall, in keyword-mode lorebook entries (or wherever the entry template puts `{{date}}`), in what the memory model is told each character already knows, and in overviews, merges, regrouping and storyline summaries, so the model can keep the timeline straight.

Set a date on one memory in its editor, or when you add a memory. Selecting a range is the quickest way to date a stretch of the story: in the "All characters" view, tick the first memory of the day and Shift+tick the last (or use "Select range" and two taps), then set the date. A range follows the list as it is shown; in the by-character view, memories in collapsed groups are left out. Shift+ticking a memory to untick it clears the range instead. To date many at once, use "Select" in the memory list, tick the memories (across characters, or filter to a storyline and "select all shown"), pick a date, and press "Set date"; "Remove" takes the date off. Every date field is a dropdown of the dates already in use, in date order, with "New date…" at the end to type a new one (and "No date" in the editor). Only dates that at least one memory has are listed: when you change, take off or delete the last memory with a date, it disappears from every dropdown, the date filter and the Dates section straight away. The typing boxes tell the browser not to keep its own history of typed dates, so old dates don't reappear as browser suggestions. A date shows as a small badge before the memory in the list.

**Dates written by the memory model.** With "Let the memory model date new memories" turned on (it is off by default), the request that reads new messages also asks the memory model to date each memory. It is shown the dates already in use, in your date order, and the latest date before the messages, so it can keep your style and count on from there: "the next morning" after "Day 3, evening" becomes "Day 4, morning", and "later that night" keeps the day. It is told to date a memory only when the messages state or clearly imply when it happened, and to leave it empty otherwise. An empty date is then filled by "New memories take the latest in-story date" if that is on. Dates the model wrote show with a small wand icon until you change them in the editor, with "Set date", or in the Dates section, so you can tell its dates from yours. Messages read again after an edit or swipe keep the date they had, not a new guess. This adds no request: it is part of the reading request, with a short list of dates and a date field per memory in the reply. It works with a customised extraction prompt too, because the date instructions are added after it.

**Changing a date everywhere.** The "In-story dates" section of the panel lists every date in use with how many memories have it. The pen changes that date on all of those memories at once, for example to fix "Day 3" to "Day 4" or to rename "Day 1" to "1 Frostmoon". If you type a date that is already in use, the two become one. Merged memories whose range starts or ends with that date are changed too, so "Day 1 – Day 2" becomes "1 Frostmoon – Day 2", and so are the originals kept inside merged memories and dates waiting to be given back to re-read messages. The calendar-cross icon takes the date off all of its memories (asking first, if delete confirmations are on), and the filter icon shows only those memories. None of this counts as editing the memories, so they can still be merged.

**Sorting by date.** The "Story order" dropdown above the memory list switches to "By date", which lists memories under a heading for each date, in date order, with undated memories last; within a date they stay in story order. It works in both the by-character and the all-characters views. The date filter next to it shows only one date, or only undated memories. Dates start in the order they first come up in the story. Use the arrows in the "In-story dates" section to change it, "Sort by number" to order them by their numbers (Day 2 before Day 10), or "Story order" to go back. A date added later goes after the date that comes before it in the story. While sorted or filtered by date, the move arrows are hidden, because memories can only be moved in story order.

Dating a memory doesn't count as editing it, so dated memories can still be merged. The memory model is told which memories it may combine and replies with the ones each merged memory came from, so each merged memory gets the date of its own originals ("first – last" when they differ) and sits in the story where the earliest of them did. Each original keeps its own date in case it is restored. How dates limit merging is a setting: "No time skipped" (the default) lets memories with different dates merge only when the story goes straight from one date to the next, so a jump such as Day 2 to Day 9 (or Day 1, morning to Day 3, evening), another date anywhere in the chat between them, a memory you edited between them, or a change between dated and undated memories keeps them apart. "Same date only" never combines different dates (undated memories merge only with each other); it never blurs anything together, but when most memories have different dates little gets merged and the lorebook keeps growing. When an edited or swiped message is read again, its new memories get the date the old ones had. With "New memories take the latest in-story date" turned on, every new memory is given the latest date before it in the story, so you only need to set a date when time moves on.

## Narrator cards

If a card is a narrator or storyteller rather than a character, turn it off under Characters ("Save memories for ..."). It then gets no memories of its own, and the side characters it plays get theirs instead: when one of them is mentioned in the recent messages, their memories are recalled in its place, with the full number of memories a main character would get. Keep side character tracking on when you use this. The setting is saved per card, so a narrator card stays a narrator in every chat.

## Keeping memories in step with the chat

Each batch of messages that has been read is remembered by a fingerprint of its messages. If you edit, swipe, or delete a message that was already read, the memories from that batch are removed and those messages are read again. After a deletion the other batches are found again at their new positions, so only the affected part is redone. By default the newest reply is held back and only read once the next reply arrives, so swiping the latest reply usually needs no rollback at all.

Branching a chat copies its lorebook, so the branch and the original each keep their own memories from that point on.

When a character collects many memories, the oldest ones can be merged into fewer, denser entries. A merged entry keeps a record of the memories it came from, so if a rollback reaches one of them, the merged entry is taken apart and the surviving originals come back.

## Look

This extension is part of the Starkit family and has three looks. Space Age, the default, is a retro '72 style with sunset stripes, gold labels and pill buttons. Cosmic Arcade is neon mint, magenta and yellow on near-black, with pixel section titles, a blinking cursor after the name, buttons that press into hard drop shadows, and faint CRT scanlines. Both use fonts bundled in `fonts/` so they work offline (Righteous, Space Mono, Silkscreen and Space Grotesk, all under the SIL Open Font License, see `fonts/OFL.txt`). Classic is how this extension looked before version 2: it follows your SillyTavern theme and adds nothing of its own beyond the layout fixes described below.

Memory Clusters draws only its settings panel (the memory list, storylines and dates all live inside it), so it has a single Look dropdown, at the bottom of its settings, labelled "Settings panel". That dropdown changes this extension only. The Starkit Hangar (https://github.com/aware-maybe/Starkit-Hangar) has a panel dropdown for the whole family: changing it there restyles every Starkit extension at once, this one included, and replaces the choice made here. Changes show straight away, and the choice is saved in `extensionSettings.starkit.ships.smc`.

## On a phone

Every look, Classic included, has a phone layout. On a touch screen the buttons are at least 38 pixels tall, and the pencil, bin, date and arrow icons have tap areas of about 34 pixels, so they can be hit with a thumb. On a narrow screen each memory takes two lines, its text across the full width and its controls underneath, the edit form stacks its fields with Save and Cancel kept in view at the bottom, the toolbar dropdowns sit two to a row, and the memory list scrolls inside its own box no taller than about two thirds of the screen. Dragging with the grip works by touch as well as with a mouse.

## Installation

In SillyTavern, open Extensions, choose "Install extension", and paste this repository's URL:

```
https://github.com/aware-maybe/StarKit--Memory-Clusters
```

The settings appear under Extensions as **Memory Clusters**.

## Settings

**Recall method.** This is the first section in the settings. Its one dropdown picks Vector, Smart or Keyword, and only the settings for the method you pick are shown under it.

With Vector, you choose the embedding source. "SillyTavern local (Transformers)" runs on the SillyTavern server with no setup; the model downloads on first use. "SillyTavern Vector Storage's source" uses whatever source, model and key you set up in SillyTavern's Vector Storage extension (OpenAI, Cohere, Ollama, llama.cpp, and the others it supports, except the ones that embed in the browser). "Ollama" and "OpenAI-compatible" call an embedding endpoint directly; their vectors are cached in the browser so each memory is only embedded once, and again only if its text changes. You also set the minimum similarity a memory needs to be recalled.

With Smart, you set the five weights, the recency half-life (after how many newer memories the recency bonus halves), and how many of the latest batches count when deciding which storylines are active.

Vector and Smart then share the "What gets recalled" settings: how many memories are recalled, how many recent messages form the search, how many of the newest are always included, the importance threshold for memories that are always included, the overview settings, and where the block is injected.

With Keyword, you set whether card characters' memories are always active, whether entries are marked for SillyTavern's Vector Storage, and the World Info position, depth, role and order of the entries. These only matter for Keyword, because with the other two methods the entries are switched off for World Info.

**Update frequency.** These follow the approach of [Summaryception](https://github.com/Lodactio/Extension-Summaryception). "Update every N replies" sets how many new character replies wait before an update runs. "Hold back the newest replies" leaves the latest N replies unread so swipes don't trigger rollbacks. "Replies per request" sets how many replies go to the memory model in one request. Updates always wait until SillyTavern has finished generating, and "Delay after a reply" adds extra time on top. When you open an old chat with many unread replies you are asked whether to read them all, skip the history and start from here, or decide later.

**Characters.** Whether each card in the chat keeps memories, whether to track named side characters and your persona, and how many existing memories per character are shown to the memory model so it doesn't repeat itself.

The section also lists every character who has memories in this chat, with how many each has. Tap one to open its settings, which have two buttons. "Clear all memories" deletes all of that character's memories and their overview, after asking; the character stays in the list and gets memories from new messages as before. "Remove" deletes them too, after asking, and the character gets no new memories in this chat, even when messages are read again after an edit, a swipe or a rebuild. A removed card is only removed from this chat; the card itself and other chats are not changed. "Add a character" asks for a name and gives that character memories in this chat: they are named to the memory model with the rest of the cast, so this works even with side character tracking off, which lets you track only the side characters you choose. Type the name of someone you removed to bring them back; memories deleted when they were removed don't come back by themselves. Who was added and who was removed is saved with the chat.

**Lorebook.** By default each chat gets its own lorebook, named with a prefix you can change and bound to the chat as its chat lorebook. You can instead use one shared lorebook. If a chat already has a chat lorebook, memories are added to it. You can also set the entry text template, and when and how old memories are merged.

**Memory model connection.** The same four options as Summaryception, using its connection code: the main API (your current connection), a saved Connection Profile, Ollama, or any OpenAI-compatible endpoint. Failed requests are retried with backoff, and a request timeout stops a model that hangs. Using a separate, cheaper model here keeps memory updates from slowing your main chat. "Test memory model" checks that the model answers with the expected JSON.

**Prompts.** The system prompt, the extraction prompt, the merge prompt and the overview prompt can all be edited and reset. If you never changed the extraction prompt, it is updated to the new version automatically; if you customized it, reset it to get the importance, storyline and entity fields that smart recall uses. The extraction prompt's reply has to be JSON in the shape the default prompt asks for.

## Panel and commands

The panel shows which lorebook the chat uses, how many messages have been read, how many replies are waiting, and every memory grouped by character, with the character's overview on top, an icon for how it was learned (experienced, witnessed, told), a star on important memories, and a button to delete it. Hover over a memory to see its importance and storyline. Deleting asks for confirmation first (you can turn that off), and a notification confirms what was deleted.

Every memory and overview has a pencil button that opens an editor right in the list. For a memory you can change its text, how the character learned it (experienced, saw or overheard, or was told) and from whom, its importance from 1 to 10, its storyline and its keywords; for an overview, its text. Save with the button or Ctrl+Enter, cancel with the button or Escape. Saving writes the change straight into the lorebook, re-vectorizes that character's memories when the text changed (in vector mode), and a notification confirms it. Edited memories are marked with a small pen icon and are treated as yours: they are never merged into other memories, and they stay even if the messages they came from are edited and rolled back (those messages are still read again, so the model may add its own version of the fact next to yours, which you can delete). Changing a memory's text drops that character's overview so it is rewritten from the corrected memories at the next update, unless you edited the overview yourself. An overview you edited is kept through rollbacks and deletions, and it is used as the starting point when it's next rewritten with new memories, so your corrections carry forward. Delete it with the bin icon if you want it written fresh. Editing a lorebook entry directly in SillyTavern's World Info editor also works; the panel shows the edited text, though only edits made here are protected from rollback and merging. "Preview recall" shows exactly what the current character would recall right now. "Rebuild" deletes this chat's memories and reads the whole chat again.

Memories are listed in story order: where they happen in the chat, not when they were saved. Each memory is tied to the batch of messages it came from, and within a batch it keeps the order the memory model wrote them in. When messages are deleted the batches are found again at their new positions, and when an older message is edited and read again, its new memories go back to that point in the story instead of to the end. Recall uses the same order, so "the newest memories" and smart recall's recency really mean the latest in the story.

The dropdown above the list switches between two views. "By character" groups the memories under each character, with the character's overview on top. "All characters" shows every character's memories in one flat list, in story order, with each row naming the character it belongs to, so you can read the whole chat's memories as one timeline. Editing, deleting, dates, Select and the storyline filter work the same in both views. Moving a memory in the flat list places it among everyone's memories (its place in its own character's list follows from that). Overviews are only shown in the by-character view. The choice is remembered.

To write a memory yourself, use "Add a memory" above the list (pick the character, or "New side character…" to start one) or the "Add a memory for …" button at the end of a character's list. The form has the same fields as the editor. A new memory is placed as that character's newest; it counts as edited by you, so it is never merged and stays through rollbacks, and it is marked with a small person-plus icon. Adding a memory drops the character's overview so it is rewritten with it at the next update (unless you edited the overview yourself), and in vector mode it is vectorized straight away.

To reorder, use the up and down arrows on a memory, or drag it by its grip. Moving a memory changes where it sits in that character's story, which also changes what recall treats as recent. A moved memory is pinned to the batch of messages next to its new place, so it stays there when messages are deleted or read again; if that batch is undone, it keeps its position in the chat.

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
