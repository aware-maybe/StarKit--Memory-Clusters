# 💫Starkit Memory Clusters

```
https://github.com/aware-maybe/StarKit--Memory-Clusters
```

To install it, open Extensions in SillyTavern, choose "Install extension", and paste the link above. The settings show up under Extensions as **Starkit Memory Clusters**. You can also install it from the Starkit Hangar (https://github.com/aware-maybe/Starkit-Hangar).

⚠️ Install from the main branch. The testing branch is where I try new things first, so it may break and it updates a lot. Use it only if you're fine with an update notice almost every time you open SillyTavern. If you're on it, a "Testing" tag shows next to the name in the settings.

## 💫What it does

This extension gives each character in your chat their own memory. As you chat, it writes down what each character lives through, sees, hears, or is told. It saves these memories in a lorebook, one entry per memory.

Each character only remembers what they were really there for. If a character leaves the room, they don't learn what was said after they left. A secret whispered to one character stays with that character. If someone lies, the memory says the character "was told" it, not that it is true.

Right before a character speaks, the extension picks the memories that matter most right now and adds them to the prompt. That way the character remembers the right things at the right time.

## 💫How it works

Every few replies, the extension sends the newest messages to a "memory model". This can be any AI model you choose, and it can be a different, cheaper one from the one you chat with. The memory model is also told who is in the scene and what each character already remembers, so it doesn't write the same thing twice.

The memory model sends back new memories. Each one is marked with the character it belongs to. They are saved in the lorebook with names like `🧠 Alice: Bob told Alice the vault was empty`.

Every character card in the chat gets memories, and so does every member of a group chat. Side characters (NPCs) who are named in the story can get memories too. So can your own persona, if you turn that on.

## 💫Getting started

Install the extension and open a chat. Under "Memory model connection", pick which model writes the memories. "Main API" uses the one you already chat with, which is the easiest way to start. Press "Test memory model" to check that it works.


Then just chat. After a few replies, memories start to appear in the panel under "Memories in this chat". Press "Update now" if you don't want to wait. If more than 15 replies are waiting to be read, like in an old chat, you are asked whether to read them all, skip them and start from here, or decide later. You also pick how many replies go in each request. It shows how many requests that takes.

**⚠️ If you are using TauriTavern or get the following error please switch recall method to "Smart"(recommended) or "Lorebook". If you are not sure how check section "recall method"**

`Backend Error
Vector request failed: Internal error: Local embedding task failed: task 4250 panicked with message "Cache directory 
cannot be found"`

## 💫Recall method: how memories get back into the prompt

"Recall" is picking which memories are sent to the ai you are chatting with. The "Recall method" section is the first one in the settings. It has one dropdown with three choices. When you pick one, only the settings for that method are shown. You can switch at any time, and the saved memories are updated to match.

**Vector** is the default. Every memory is turned into an "embedding", which is a list of numbers that captures what the memory means. Before a character speaks, their memories are compared to the last few messages, and the ones closest in meaning are picked. You choose where the embeddings come from. "SillyTavern local" runs on your SillyTavern server and needs no setup. "SillyTavern Vector Storage's source" uses whatever you set up in SillyTavern's own Vector Storage extension. "Ollama" and "OpenAI-compatible" call an embedding service directly, and the results are saved in your browser so each memory is only sent once. You also set how close a memory has to be to get picked.

**Smart** needs no embeddings at all. It runs in your browser in a few milliseconds and sends no extra requests. It gives each memory a score from five things: how many words it shares with the recent messages, whether people, places or things from it are named in the scene (nicknames count too), whether its storyline is active right now, how important it is, and how new it is. You can change how much each one counts. It works in any language, even ones written without spaces like Japanese or Chinese, because it uses your browser's own word splitter to find where words start and end. It works best with memories the memory model wrote, because the model also notes each memory's importance, storyline, names and search words.**This is the recommended method for TauriTavern**

With Vector or Smart, only the speaking character's memories are used. In a group chat, each member only remembers their own past. Side characters who were just mentioned also get a short block of their own memories. The newest few memories are always included, and so are a character's most important ones (rated 9 or 10 out of 10 by default). That way a character never forgets a betrayal or a big secret just because nobody mentioned it this turn. In these two methods the lorebook entries are switched off for SillyTavern's World Info, so nothing is added twice. You can still read and edit them in the World Info editor.

Vector and Smart share a few more settings: how many memories are recalled, how many recent messages are used for the search, how many of the newest are always included, the importance level for memories that are always included, and where in the prompt the memories go.

**Keeping characters from knowing too much.** The model that writes replies can see the whole chat, including scenes a character wasn't in. So the memories are sent in a way that makes the rule clear. Each character's memories go inside their own `<memories of Name>` tags, with a line saying they only know what is in there and what happens in front of them. All of these go inside one `<memories of characters>` block. That block tells the model that the chat can hold scenes a character wasn't part of, and that the character knows nothing about those. It also says to follow the memories if they disagree with the chat. The character who is replying always gets their own block, even if they have no memories yet. A short reminder is also added at the very end of the chat, right before the reply is written, so the model checks its reply against the memories. You can change all three, or turn the reminder off, under Prompts. This helps a lot with good models, but a weaker model can still slip now and then, because the old scenes are still in the chat it reads.

**Keyword** lets SillyTavern's World Info turn the entries on by keyword, like any other lorebook. A card character's entries only work for that character, so they can only bring up their own memories. A side character's entries turn on when their name comes up. With Keyword you can also make card characters' memories always on, mark the entries for SillyTavern's Vector Storage, and set where in the prompt the entries go.

## 💫The memory list

The panel at the top shows which lorebook the chat uses, how many messages have been read, how many replies are waiting, and which storylines are active right now. Under "Memories in this chat" you see every memory.

The first dropdown above the list changes the view. "By character" groups the memories under each character, with that character's overview on top. "All characters" shows everyone's memories in one list, so you can read the whole chat as one timeline. Each row then says whose memory it is.

Memories are shown in story order. That means where they happened in the chat, not when they were saved. Small icons show how a character learned something (they lived it, saw or overheard it, or were told). A star marks important memories. Hover over a memory to see its importance and storyline.

**Editing.** The pencil on a memory opens an editor right in the list. You can change the text, how the character learned it and from whom, its importance from 1 to 10, its storyline, its date and its keywords. Save with the button or Ctrl+Enter. Cancel with the button or Escape. A memory you edited gets a small pen icon. It counts as yours: it is never merged into other memories, and it stays even if the messages it came from are edited later.

**Adding.** "Add a memory" above the list lets you write one yourself. Pick the character, or choose "New side character…" to start a new one. There is also an "Add a memory for …" button at the end of each character's list. A memory you add goes in as that character's newest one and gets a small person-plus icon.

**Shared memories.** Sometimes several characters are all there for the same thing, like when they watch a bridge fall together. The memory model then writes the memory once and lists everyone who shares it. Each of them gets their own copy, so each one still only remembers their own past. The copies are linked, and a small group icon shows who else has it. When you edit one copy, the same change is made to all of them. In the editor, the "Shared with" list lets you add someone who was there or take someone out. Ticking a name gives them a copy, and unticking it deletes theirs. The add form has the same list. Deleting one copy with the bin only deletes that character's copy. If a character's copy gets merged with their other memories, it stops being linked, and the others keep theirs. If you changed the prompt for reading messages, it won't ask for shared memories until you reset it.

**Always recall.** Tap the pin on a memory, or tick "Always recall" in its editor, to send it with every reply. Use it for a plan or fact a character must not lose track of. Say a friend was told on Sunday that a date is at 7. Then plans change in a scene she wasn't in. Smart or Vector recall might not pick her memory this turn, so the model only sees the new time in the chat and she seems to know it. Pin her memory and she always remembers "7". A pinned memory is sent on top of the usual picks. It is never merged, and it stays if its messages are edited later. In Keyword mode it becomes an always-on entry. Tap the pin again to turn it off.

**Deleting.** The bin icon deletes a memory. It asks first, unless you turn that off.

**Moving.** Use the up and down arrows, or drag a memory by its grip, to change where it sits in the story. This also changes which memories count as the newest.

**Selecting many.** "Select" adds a checkbox to every memory. Tick the ones you want. To pick a whole run of memories, tick the first one and hold Shift while you tick the last one, or press "Select range" and tap the first one and then the last one. Then you can give them all a storyline or a date at once.

**Moving memories to other chats.** "Export" saves all of this chat's memories to a file. "Import" copies memories into the open chat, either straight from another chat or from a file you exported. The other chat keeps its own. You then choose who gets each character's memories. The same card, your persona, and anyone with the same name are matched for you. Anyone else comes in as a new side character, or you can give their memories to someone else or leave them out. If this chat already has memories, you also choose if the new ones happened before them or after them.

Dates, storylines, pins, shared memories and other names come along. So does the overview of someone who had no memories here yet. If they did have some, their overview is written again at a later update. Memories a character already has are skipped, so importing twice adds nothing. Imported memories stay when you rebuild. Names inside the text of a memory don't change. Storylines you added yourself that have a description or no memories yet only come along in a file.

"Preview recall" shows exactly what the current character would remember right now. "Rebuild" deletes this chat's memories and reads the whole chat again from the start. It asks first, and you pick how many replies go in each request.

## 💫Characters

The "Characters" section controls who gets memories.

Each card in the chat has a "Save memories for …" box. Turn it off if the card is a narrator or storyteller instead of a real character. That card then gets no memories of its own. The side characters it plays get theirs instead, and when one of them is mentioned, their memories are recalled in its place. Keep side character tracking on if you do this. This choice is saved for the card, so it stays a narrator in every chat.

You can also choose whether to track named side characters and your own persona, and how many of each character's memories the memory model sees so it doesn't repeat them.

The section lists everyone who has memories in this chat, with how many each one has. Tap a character to open their settings. "Clear all memories" deletes all of that character's memories, but keeps them in the list, and they keep getting new memories. "Remove" deletes their memories too, and they get no new ones in this chat, even when old messages are read again. Removing a card only affects this chat. The card itself and your other chats don't change. Both buttons ask first.

**One person, two characters.** Sometimes the memory model splits one person in two, like "Gorin" and "Captain Gorin". To fix this, tap one of them and press "Same person as…". Pick the other one and the name to keep. All the memories then go to that one character. If both had the same memory, only one is kept. The old name is saved as another name for them in this chat. New memories under the old name go to the right character, even when old messages are read again or you rebuild. The memory model is told about it too. A card or your persona always keeps its own name.

When two names look alike, or the memory model noted one as a nickname of the other, the list asks if they may be the same person. Nothing is combined until you say so. Press "Not the same" and it won't ask about those two again. The two can't be split apart again after you combine them. You can take the other name off with the x next to it. The old memories stay where they are, but someone with that name then counts as a new character.

"Add a character" asks for a name and gives that character memories in this chat. This works even when side character tracking is off, so you can track only the side characters you choose. Type the name of someone you removed to bring them back. Their old memories don't come back, but they get new ones. Who you added and removed is saved with the chat.

## 💫Overviews

Each character can keep an "overview". This is a short summary of everything they know: important facts, how they feel about others, promises, secrets, and things that aren't settled yet. It is sent every time they recall, so the character keeps the big picture even when the search misses something. With Keyword, it becomes a lorebook entry that is always on. An overview is only written again when the memories it came from change. Opening a chat never rewrites it. If an overview gets taken out but its memories are the same, the old one is put back without asking the model. If writing an overview fails, it is not tried again on every open. It waits until the memories change, or 12 hours have passed.

The first overview is written once a character has 8 memories. It is rewritten after every 12 new ones. You can change both numbers. Each rewrite sends one request to the memory model. If memories are deleted or undone, the overview is written again so it doesn't keep a fact that is gone. If you edited the overview yourself, your version is kept and used as the starting point for the next rewrite. When a lot of messages are waiting to be read, like when you open an old chat, the overview waits until all of them are read. Then it is written once.

##💫 Storylines

Each memory belongs to a storyline, like "the vault heist" or "Alice and Bob's rivalry". The memory model is shown the storylines already in use, so it keeps using the same names. After each batch of messages, it also says which storylines are active. Smart recall gives a boost to memories from active storylines.

The "Storylines" section lists every storyline in the order it first comes up. For each one it shows how many memories it has, which characters remember it, and whether it is active. "Show memories" shows just that storyline's memories in the list.

**Regroup with AI.** Storylines are named a few messages at a time, so the same plot can end up under two names. "Regroup with AI" sends all the memories to the memory model and sorts each one into a storyline. It keeps names that fit, joins names that are the same plot, and renames vague ones. It sends one request for every 60 memories (you can change this), and it tells you how many requests before it starts. You can use it any time the chat has memories. Storylines you set yourself are kept, unless you untick that. If anything goes wrong, nothing is changed.

**Rebuild from scratch** throws away every storyline and sorts all the memories again, without showing the model the old names. Use it when the grouping has gone badly wrong. **Reset** takes every memory out of its storyline without sending any request. The memories themselves are kept. Both ask first and can't be undone.

**Adding and removing.** "Add a storyline" lets you make one yourself, with a short description of what it is about. The memory model is told about it, so it can put memories there. "Edit" changes a storyline's description. "Rename / merge" renames it, and if you use the name of another storyline, the two are joined. "Remove" takes its memories out of it.

**Assigning by hand.** Press "Select", tick memories, type or pick a storyline, and press "Assign". "Remove" takes them out of their storyline. Storylines you set by hand are kept when you regroup.

**Summaries.** Open a storyline and press "Write summary" to get a summary of what happened, in order, and where things stand now. It sends one request. You can also write or fix a summary yourself with "Edit", or "Write it yourself" if there is none yet. Summaries are only for you to read. They are not sent to the characters, because a summary made from everyone's memories would tell each character things only the others know.

## In-story dates

Any memory can have a date from your story, written however your story keeps time. For example: "Day 3, evening", "12 Frostmoon 1203", or "the night of the ball". The date is shown to the AI in front of the memory, like `[Day 3, evening] Gorin hid the key…`, so it can keep the timeline straight.

Set a date in a memory's editor, or when you add one. To date many memories at once, use "Select", tick them, pick a date, and press "Set date". Picking a range with Shift is the fastest way to date a whole stretch of the story. Every date box is a dropdown of the dates already in use, with "New date…" at the end for typing a new one. A date with no memories left is taken off every list right away.

Turn on "New memories take the latest in-story date" and every new memory gets the latest date before it in the story. Then you only need to set a date when time moves on.

**Dates from the memory model.** Turn on "Let the memory model date new memories" (it is off by default) and the memory model dates each new memory itself. It sees the dates you already use, so it keeps your style and counts on from there. For example, "the next morning" after "Day 3, evening" becomes "Day 4, morning". It only adds a date when the messages make the time clear. Its dates show a small wand icon until you change them. This adds no extra request.

When messages are read again, for example after an edit or a branch, their new memories get the old date back. If the old memories had different dates, one date can't fit them all. Then the memory model dates them again, or they come back with no date if that setting is off.

**Changing a date everywhere.** The "In-story dates" section lists every date with how many memories have it. The pen renames that date on all of them at once. If you type a date that is already in use, the two become one. The calendar icon takes the date off all of them. The filter icon shows only those memories.

**Sorting by date.** The second dropdown above the list switches from "Story order" to "By date". Memories are then listed under a heading for each date, with undated ones last. The date filter next to it shows just one date. You can change the order of the dates with the arrows in the "In-story dates" section, or press "Sort by number" to put Day 2 before Day 10.

##💫 Merging old memories

When a character has lots of memories, the oldest ones are merged into fewer, fuller ones. By default this starts when a character has more than 60 memories, and their 20 oldest are merged. You can change both numbers in the Lorebook section, or turn merging off. Memories you wrote, edited or pinned yourself are never merged.

Dates matter when merging. With "No time skipped" (the default), memories with different dates are only merged if the story goes straight from one date to the next. A jump like Day 2 to Day 9 keeps them apart. With "Same date only", only memories with the exact same date are merged. That never mixes dates, but if most memories have different dates, the lorebook keeps growing. A merged memory gets the dates of the memories it came from, like "Day 1 – Day 2".

## When you edit, swipe or delete messages

The extension remembers exactly which messages each batch of memories came from. If you edit, swipe or delete a message it already read, the memories from that part are removed and those messages are read again. By default the newest reply waits until the next one arrives before it is read, so swiping the latest reply usually changes nothing.

If a merged memory came from messages that change, it is split back up and the memories that are still true come back. When you branch a chat, the branch gets its own copy of the lorebook, so each one keeps its own memories from then on. If you branch from an earlier message, the copy only keeps the memories from up to that message. Later memories are left out, even ones you edited, pinned or added yourself, because none of that has happened in the branch yet. If you branch from your own message, that message is read again right away, so its memories stay in the branch too. The original chat keeps all of its memories. If the copy can't be saved, a message says so, nothing is removed, and it tries again the next time you open the branch. A branch that is still using the original chat's lorebook gets its own copy when you open it.

## Other settings

**Update frequency.** How many new replies to wait for before reading, how many of the newest replies to hold back so swipes don't cause re-reads, how many replies go to the memory model in one request, and how long to wait after a reply. Updates always wait until SillyTavern has finished writing a reply. Catching up has its own size. When a lot of replies are waiting, like in an old chat or after a rebuild, 12 replies go in each request instead of 4, so there are fewer requests to wait for. While it catches up, merging, overviews and vectors wait until every message is read. Then each is done once. These follow the approach of [Summaryception](https://github.com/Lodactio/Extension-Summaryception).

**Lorebook.** By default each chat gets its own memory lorebook. You can change the start of its name, or use one shared lorebook instead. A chat has only one chat lorebook slot, and the memory lorebook stays out of it, so you can put your own lorebook there. World Info still reads the memory lorebook and checks its keywords like any linked lorebook. Older chats that had the memory lorebook in the slot get it taken out the next time you open them. If you would rather link it to the slot, turn on "Link the memory lorebook as the chat lorebook". Then, if a new chat already has a chat lorebook, memories are added to that one. You can also change how each entry's text is written, and the merge settings above.

**Hiding memory lorebooks.** Each chat gets its own memory lorebook, so SillyTavern's lorebook lists can fill up with them. Turn on "Hide memory lorebooks from SillyTavern's lorebook menus" in the Lorebook section to take them out of those lists: the World Info editor, the always-on list, and the pickers for chat, character and persona lorebooks. They are not deleted and still work. The open chat's own lorebook always stays in the lists, so "Open lorebook" still works. So does any lorebook that is in use, like one you made always-on. A shared lorebook is never hidden. Turn the setting off and they all come back. It is off by default.

**Memory model connection.** Four choices: the main API you already chat with, a saved Connection Profile, Ollama, or any OpenAI-compatible service. Failed requests are tried again, and a time limit stops a model that hangs. Using a smaller, cheaper model here keeps memory updates from slowing down your chat. "Test memory model" checks that it works. If the model thinks out loud before it answers, that thinking is removed before the reply is read. Tags like `<think>` are found even when one is inside another. So are the tags in SillyTavern's Reasoning formatting and in every reasoning template you saved, even ones that aren't picked right now. If a reply starts with some other tag before its answer, like `<생각>` or `<мысли>`, the extension finds that tag by itself. It adds it under "Extra thinking tags" and tells you. You can add or remove tags there yourself too. Sometimes a model thinks so long that it runs out of room and never gives an answer. With a Connection Profile and no length set, the extension asks once more with twice the room (8192 tokens). If there is still no answer, it tells you to raise the response length or turn down the model's thinking.

**Thinking.** This sets how much the memory model thinks before it answers: Off, Low, Medium, High or XHigh. Less thinking is faster and uses fewer tokens. Memory work rarely needs much, so Off or Low is a good place to start. "Model's own setting" is the default. It sends nothing, so your preset or provider decides, just like before. With the Main API, this only works for Chat Completion. It changes Reasoning Effort just while a memory request runs, then puts yours back. Some models can't think at all, and some always think, so the setting may not change them. If a provider refuses the setting, the extension asks again without it and stops sending it to that model.

**Prompts.** You can edit and reset every prompt the extension sends. That includes the wrappers around the memories and the reminder at the end of the chat. If you never changed the reading prompt, it updates by itself when the extension does. If you changed it, reset it to get new features like importance and storylines.

## 💫Slash commands

`/memories-update` reads all unread messages now, including the ones held back.

`/memories-recall` shows what the current character would remember right now.

`/memories-pause` pauses or restarts automatic updates.

## On a phone

The extension works well on a phone in every look. Buttons and icons are big enough to tap with a thumb. Each memory takes two lines, with its text on top and its buttons below. The edit form stacks its boxes and keeps Save and Cancel in view. The memory list scrolls inside its own box. Dragging works by touch.

## 💫Good to know

Group chats work. Each member is tracked on their own, and recall follows whoever is speaking.

How good the memories are depends on the memory model. A model that follows instructions well and writes clean JSON works best. If the model's reply can't be read, that batch is skipped and tried again at the next update.

You need a recent SillyTavern (2025 or later).

## 💫Look

This extension has three looks, like the rest of the Starkit family: Space Age (the default), Cosmic Arcade, and Classic, which follows your SillyTavern theme and is how the extension looked before version 2. Pick one in the Look box at the bottom of the settings, or in the Starkit Hangar to change every Starkit extension at once. The fonts are included in `fonts/` (SIL Open Font License, see `fonts/OFL.txt`).

##💫 License

AGPL-3.0. The connection code (`connectionutil.js`) is adapted from [Summaryception](https://github.com/Lodactio/Extension-Summaryception) by Lodactio, which is also AGPL-3.0, and the pacing, retry and timeout logic follows its design.
