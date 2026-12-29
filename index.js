/**
 * Starkit Memory Clusters — per-character memory lorebooks for SillyTavern
 *
 * Reads the chat in batches, asks an LLM what each character experienced,
 * witnessed or was told, and writes those memories into a lorebook, one
 * entry per memory, tagged with the character it belongs to. A character's
 * entries never include things that character could not know.
 *
 * Recall works two ways:
 *   keyword  SillyTavern's World Info activates entries by keyword; card
 *            characters' entries carry a character filter, so only the
 *            character who is speaking gets their own memories.
 *   vector   Entries are embedded; before each reply the speaking character's
 *            memories are ranked against the recent chat and the best ones
 *            are injected.
 *
 * Connection handling, retries, request timeouts and the "every N turns"
 * pacing follow Summaryception by Lodactio (AGPL-3.0).
 *
 * AGPL-3.0
 */

import {
    sendSummarizerRequest,
    SOURCE,
    populateProfileDropdown,
    fetchOllamaModels,
    getConnectionDisplayName,
    thinkingLevel,
} from './connectionutil.js';
import * as Vec from './embeddings.js';
import * as Lore from './lorebook.js';
import * as Smart from './smartrecall.js';

const MODULE = 'memory_clusters';
const LOG = '[MemoryClusters]';
const TITLE = 'Memory Clusters';
const VERSION = '2.4.0';
const ABORTED = 'Aborted by user';
const STORE_VERSION = 1;

const ACTIVATION = Object.freeze({ KEYWORD: 'keyword', VECTOR: 'vector', SMART: 'smart' });
const KIND = Object.freeze({ CARD: 'card', NPC: 'npc', USER: 'user' });

const TUNING = Object.freeze({
    modelDateList: 40,          // dates in use shown to the memory model when it dates memories
    maxRetries: 4,
    retryBaseDelay: 2_000,
    retryMaxDelay: 60_000,
    retryableStatuses: [429, 500, 502, 503, 504],
    generationIdlePoll: 1_000,     // ms between "is ST still generating?" checks
    generationIdleSettle: 1_500,   // ms ST must stay idle before we start
    messageReceivedDelay: 500,
    catchUpBatches: 3,        // with this many batches waiting, it is a catch-up (see catchUp)
    catchUpMergeRounds: 30,
    castOthersMax: 30,          // known side characters not named in the passage that are still listed to the model
    digestRetryHours: 12,       // a failed overview is asked for again after this long, if its memories didn't change   // most merge requests per character at the end of a catch-up
    verifyDelay: 800,              // debounce for edits / deletions / swipes
    recallTimeout: 20_000,         // ms before vector recall gives up and uses recent memories
    maxMemoryWords: 60,
    maxKeys: 6,
    maxEntities: 8,
    maxThreads: 25,           // existing thread names shown to the extractor
    regroupChunk: 60,         // memories per regroup request (default)
    threadSummaryMax: 150,    // memories sent for one storyline summary (most important kept)
    miscThread: 'Daily life', // storyline for everyday background
    digestSourceMax: 120,     // memories sent when writing an overview
    commentPreview: 60,
    topDepth: 10_000,
});

const INJECTION_POSITIONS = Object.freeze({ after_main: 0, in_chat: 1, chat_top: 1, before_main: 2 });
const INJECTION_ROLES = Object.freeze({ system: 0, user: 1, assistant: 2 });
const IGNORED_NAMES = new Set(['', 'everyone', 'all', 'narrator', 'unknown', 'none', 'nobody', 'the group', 'group', 'system', 'crowd', 'n/a']);

// ─── Prompts ─────────────────────────────────────────────────────────

const DEFAULT_SYSTEM_PROMPT =
    'You are a meticulous continuity tracker for an interactive story. You record what each character knows, ' +
    'strictly from that character\'s own point of view. You reply with valid JSON only.';
const LEGACY_SYSTEM_PROMPT_V1 =
    'You are a meticulous continuity tracker for an interactive story. You record what each character knows, ' +
    'strictly from that character\'s own point of view. You reply with valid JSON only: no preamble, no commentary, no markdown.';

const DEFAULT_EXTRACT_PROMPT = `<cast>
{{cast}}
</cast>

<what_each_character_already_knows>
{{known}}
</what_each_character_already_knows>

<existing_story_threads>
{{threads}}
</existing_story_threads>

<new_passage>
{{passage}}
</new_passage>

Update each character's personal memory using ONLY the new_passage.

A character learns something only if they:
- experienced or did it themselves,
- witnessed it (they were present and could see or hear it), or
- were told it (someone said it to them, they overheard it, or they read it).

A character does NOT learn:
- events that happened while they were absent, asleep, unconscious, or out of earshot;
- another character's private thoughts, feelings or plans that were never said aloud or shown;
- narration only the reader can see (scenes elsewhere, hidden motives, foreshadowing).

Secrets and lies: if a character was told something untrue or one-sided, record that they were told it (for example "Bryn told Mara the vault was empty"), never as plain fact. A secret stays with only the characters who know it.

{{npc_rule}}
{{user_rule}}

Write each memory as one short sentence in third person, past tense, at most 35 words, naming people instead of using "you" or "I". One fact per memory. Skip small talk and anything already listed under what_each_character_already_knows unless it changed. When several characters learn the same thing in the same way (for example they were all there and saw it happen), write it once: put one of them in "character" and everyone else who shares it in "shared_with". Write separate memories when they learned it differently, for example when one saw it and another was only told, or when it means something different to each of them.

For each memory also give:
- importance: 1 to 10, how much it will matter to that character later. 1-3 small details; 4-6 useful facts; 7-8 plans, promises, debts, injuries, discoveries; 9-10 betrayals, deaths, deep secrets, life-changing events, or a real change in a relationship.
- thread: the storyline it belongs to, as a short name of 2-5 words. Reuse a name from existing_story_threads whenever it fits; only invent a new one for a genuinely new storyline.
- entities: the named people, places, objects and groups it involves, each with the nicknames, titles or descriptions the story uses for them (for example {"name":"Gorin","aliases":["the guard","old Gorin"]}).
- keys: 3-6 search words, including synonyms and related words a later scene might use (for example "sword, blade, weapon").
Also list in active_threads every storyline that is active in this passage.

Reply with JSON only, in this shape:
{"active_threads":["<thread name>"],"memories":[{"character":"<exact name>","shared_with":["<other exact names who share this memory, or empty>"],"how":"experienced|witnessed|told","source":"<who told them, or empty>","memory":"<the memory>","importance":5,"thread":"<thread name>","entities":[{"name":"<name>","aliases":["<alias>"]}],"keys":["<search words>"]}]}
If nobody learned anything new, still list active_threads and reply with an empty memories list.`;

const DEFAULT_CONSOLIDATE_PROMPT = `<memories_of_{{character}}>
{{memories}}
</memories_of_{{character}}>

These are memories belonging to {{character}}, oldest first, each with its storyline, importance (1-10) and, when it has one, its date in the story. They are split into groups. Merge each group on its own, into at most the number of memories its heading allows. Never combine memories from different groups: they happened at different times.

Keep every distinct fact: names, places, promises, secrets, debts, relationships, who told {{character}} what, and anything {{character}} was told that may be untrue (keep it phrased as "was told"). Drop exact repeats and trivia. Prefer merging memories from the same storyline. Do not add anything that is not in the list. Write in third person, past tense, naming people explicitly. Each merged memory may be up to 60 words. Give each merged memory the highest importance of the memories it combines, and its storyline.

Reply with JSON only, in this shape:
{"memories":[{"from":[1,2,3],"memory":"<merged memory>","importance":5,"thread":"<storyline>","keys":["<3-6 search words>"]}]}
"from" lists the numbers of the memories that merged memory combines, all from the same group.`;

const DEFAULT_DIGEST_PROMPT = `<previous_overview>
{{previous}}
</previous_overview>

<memories_of_{{character}}>
{{memories}}
</memories_of_{{character}}>

Write an updated overview of what {{character}} knows: the most important facts, relationships, promises, secrets and unresolved situations in {{character}}'s story so far, using only the previous overview and the memories above (importance 1-10 in brackets). Keep what still holds from the previous overview and update what changed. Write in third person from {{character}}'s point of knowledge, at most {{words}} words, as plain prose. Never add anything that is not in the text above. Reply with the overview only.`;

const DEFAULT_REGROUP_PROMPT = `Below are memories that characters in a story have, numbered and in story order. Each says which character has it and how they learned it. Sort them into storylines.

A storyline is one ongoing plot or situation that runs across several scenes: a quest, a mystery, a relationship, a conflict, a scheme, a journey. Everyday background that belongs to no plot goes in "{{misc}}".

Rules:
- Prefer a few broad storylines over many narrow ones. Memories about the same events belong to the same storyline, even when different characters remember them.
- Use these storylines, with this exact spelling, wherever they fit (some have a description after the colon; reply with the name only):
{{known}}
- The memories currently use these names; keep a name if it fits, rename it if it is vague, merge names that are the same plot:
{{current}}
- New names: 2 to 5 words, title case, specific to this story.
- Every numbered memory gets exactly one storyline.

<memories>
{{memories}}
</memories>

Reply with JSON only, giving the storyline for every number:
{"assign":{"1":"<storyline>","2":"<storyline>"}}`;

const DEFAULT_THREAD_SUMMARY_PROMPT = `Write a chronological summary of the storyline "{{storyline}}" from the memories below. They are in story order; each says which character remembers it and how they learned it.

- Tell what happened in the order it happened, as short past-tense prose.
- When several characters remember the same event, tell it once.
- Say who knows what when it matters, for example a secret only one character was told, or a lie someone believes.
- Use only what is in the memories. Don't invent events or guess what happens next.
- End with where the storyline stands now.
- At most {{words}} words. Plain text, no headings or lists.

<memories>
{{memories}}
</memories>`;

const DEFAULT_ENTRY_TEMPLATE = '[{{character}}\'s memory] {{memory}}';

/** One character's memories, as sent before a reply. */
const DEFAULT_INJECT_TEMPLATE = `<memories of {{character}}>
These are the memories of {{character}}. {{character}} only knows what is in these memories and what happens in front of them in the current scene.
{{digest}}
{{memories}}
</memories of {{character}}>`;

/** Wraps every character's memories, with the rules for using them. */
const DEFAULT_INJECT_WRAPPER = `<memories of characters>
Each character below has their own memories. A character only knows what is in their own memories and what happens in front of them in the current scene. They may also remember other things they lived through or were told earlier, but never anything from a scene they were not in.
The chat history can include scenes a character was not part of, such as conversations they did not hear or plans made without them. They know nothing about those, even if it seems like they should. If the chat and a character's memories disagree about what that character knows, follow their memories.
Read each character's memories carefully before writing their reply, and check the reply against them again before you finish.

{{characters}}
</memories of characters>`;

/** Sent at the very end of the chat, so the rule is fresh when the reply is written. */
const DEFAULT_INJECT_REMINDER = `[Before you finish this reply, check it against <memories of characters>: {{character}} must not mention or act on anything that is not in their memories or happening in front of them now, even if it appears earlier in the chat.]`;

const LEGACY_INJECT_TEMPLATE_V2 = `[Memories of {{character}}: only things {{character}} personally experienced, witnessed or was told. {{character}} knows nothing else about past events beyond these and what is in the current scene.]
{{digest}}
{{memories}}`;

const LEGACY_REGROUP_PROMPT_V1 = `Below are memories that characters in a story have, numbered and in story order. Each says which character has it and how they learned it. Sort them into storylines.

A storyline is one ongoing plot or situation that runs across several scenes: a quest, a mystery, a relationship, a conflict, a scheme, a journey. Everyday background that belongs to no plot goes in "{{misc}}".

Rules:
- Prefer a few broad storylines over many narrow ones. Memories about the same events belong to the same storyline, even when different characters remember them.
- Keep these storylines, with this exact spelling, wherever they fit:
{{known}}
- The memories currently use these names; keep a name if it fits, rename it if it is vague, merge names that are the same plot:
{{current}}
- New names: 2 to 5 words, title case, specific to this story.
- Every numbered memory gets exactly one storyline.

<memories>
{{memories}}
</memories>

Reply with JSON only, giving the storyline for every number:
{"assign":{"1":"<storyline>","2":"<storyline>"}}`;

const LEGACY_EXTRACT_PROMPT_V2 = `<cast>
{{cast}}
</cast>

<what_each_character_already_knows>
{{known}}
</what_each_character_already_knows>

<existing_story_threads>
{{threads}}
</existing_story_threads>

<new_passage>
{{passage}}
</new_passage>

Update each character's personal memory using ONLY the new_passage.

A character learns something only if they:
- experienced or did it themselves,
- witnessed it (they were present and could see or hear it), or
- were told it (someone said it to them, they overheard it, or they read it).

A character does NOT learn:
- events that happened while they were absent, asleep, unconscious, or out of earshot;
- another character's private thoughts, feelings or plans that were never said aloud or shown;
- narration only the reader can see (scenes elsewhere, hidden motives, foreshadowing).

Secrets and lies: if a character was told something untrue or one-sided, record that they were told it (for example "Bryn told Mara the vault was empty"), never as plain fact. A secret stays with only the characters who know it.

{{npc_rule}}
{{user_rule}}

Write each memory as one short sentence in third person, past tense, at most 35 words, naming people instead of using "you" or "I". One fact per memory. Skip small talk and anything already listed under what_each_character_already_knows unless it changed. When several characters learn the same thing, write a separate memory for each of them, phrased from their own position.

For each memory also give:
- importance: 1 to 10, how much it will matter to that character later. 1-3 small details; 4-6 useful facts; 7-8 plans, promises, debts, injuries, discoveries; 9-10 betrayals, deaths, deep secrets, life-changing events, or a real change in a relationship.
- thread: the storyline it belongs to, as a short name of 2-5 words. Reuse a name from existing_story_threads whenever it fits; only invent a new one for a genuinely new storyline.
- entities: the named people, places, objects and groups it involves, each with the nicknames, titles or descriptions the story uses for them (for example {"name":"Gorin","aliases":["the guard","old Gorin"]}).
- keys: 3-6 search words, including synonyms and related words a later scene might use (for example "sword, blade, weapon").
Also list in active_threads every storyline that is active in this passage.

Reply with JSON only, in this shape:
{"active_threads":["<thread name>"],"memories":[{"character":"<exact name>","how":"experienced|witnessed|told","source":"<who told them, or empty>","memory":"<the memory>","importance":5,"thread":"<thread name>","entities":[{"name":"<name>","aliases":["<alias>"]}],"keys":["<search words>"]}]}
If nobody learned anything new, still list active_threads and reply with an empty memories list.`;

const LEGACY_EXTRACT_PROMPT_V1 = `<cast>
{{cast}}
</cast>

<what_each_character_already_knows>
{{known}}
</what_each_character_already_knows>

<new_passage>
{{passage}}
</new_passage>

Update each character's personal memory using ONLY the new_passage.

A character learns something only if they:
- experienced or did it themselves,
- witnessed it (they were present and could see or hear it), or
- were told it (someone said it to them, they overheard it, or they read it).

A character does NOT learn:
- events that happened while they were absent, asleep, unconscious, or out of earshot;
- another character's private thoughts, feelings or plans that were never said aloud or shown;
- narration only the reader can see (scenes elsewhere, hidden motives, foreshadowing).

Secrets and lies: if a character was told something untrue or one-sided, record that they were told it (for example "Bryn told Mara the vault was empty"), never as plain fact. A secret stays with only the characters who know it.

{{npc_rule}}
{{user_rule}}

Write each memory as one short sentence in third person, past tense, at most 35 words, naming people instead of using "you" or "I". One fact per memory. Skip small talk and anything already listed under what_each_character_already_knows unless it changed. When several characters learn the same thing, write a separate memory for each of them, phrased from their own position.

Reply with JSON only, in this shape:
{"memories":[{"character":"<exact name>","how":"experienced|witnessed|told","source":"<who told them, or empty>","memory":"<the memory>","keys":["<2-4 short keywords: names, places, objects>"]}]}
If nobody learned anything new, reply {"memories":[]}`;

const LEGACY_CONSOLIDATE_PROMPT_V2 = `<memories_of_{{character}}>
{{memories}}
</memories_of_{{character}}>

These are memories belonging to {{character}}, oldest first, each with its storyline and importance (1-10). Merge them into at most {{target}} memories.

Keep every distinct fact: names, places, promises, secrets, debts, relationships, who told {{character}} what, and anything {{character}} was told that may be untrue (keep it phrased as "was told"). Drop exact repeats and trivia. Prefer merging memories from the same storyline. Do not add anything that is not in the list. Write in third person, past tense, naming people explicitly. Each merged memory may be up to 60 words. Give each merged memory the highest importance of the memories it combines, and its storyline.

Reply with JSON only, in this shape:
{"memories":[{"memory":"<merged memory>","importance":5,"thread":"<storyline>","keys":["<3-6 search words>"]}]}`;

const LEGACY_CONSOLIDATE_PROMPT_V1 = `<memories_of_{{character}}>
{{memories}}
</memories_of_{{character}}>

These are memories belonging to {{character}}, oldest first. Merge them into at most {{target}} memories.

Keep every distinct fact: names, places, promises, secrets, debts, relationships, who told {{character}} what, and anything {{character}} was told that may be untrue (keep it phrased as "was told"). Drop exact repeats and trivia. Do not add anything that is not in the list. Write in third person, past tense, naming people explicitly. Each merged memory may be up to 60 words.

Reply with JSON only, in this shape:
{"memories":[{"memory":"<merged memory>","keys":["<2-4 short keywords>"]}]}`;

const LEGACY_INJECT_TEMPLATE_V1 = `[Memories of {{character}}: only things {{character}} personally experienced, witnessed or was told. {{character}} knows nothing else about past events beyond these and what is in the current scene.]
{{memories}}`;

// ─── Settings ────────────────────────────────────────────────────────

const defaultSettings = Object.freeze({
    enabled: true,
    paused: false,

    // Pacing (Summaryception-style)
    turnsPerUpdate: 2,          // process once this many new replies are waiting
    holdBackTurns: 1,           // leave the newest N replies alone (swipes, edits)
    maxTurnsPerBatch: 4,        // replies sent to the LLM in one request
    catchUpTurnsPerBatch: 12,   // replies per request when catching up on a backlog or rebuilding
    updateDelaySeconds: 0,      // extra wait after a reply before processing
    backlogPromptTurns: 15,     // ask before catching up on more than this many replies
    includeHidden: false,       // read messages hidden with /hide too
    quiet: false,
    debug: false,

    // Who gets memories
    trackNpcs: true,
    trackUser: false,
    excludedCards: [],          // avatar names of cards that get no memories (narrators)
    confirmDelete: true,

    // Lorebook
    bookMode: 'per_chat',       // 'per_chat' | 'fixed'
    bookPrefix: 'Memories - ',
    fixedBookName: 'Memory Clusters',
    useChatSlot: false,         // link the memory lorebook as the chat lorebook (off: World Info is handed its entries directly)
    hideBooks: false,           // take this extension's per-chat lorebooks out of SillyTavern's lorebook menus
    ownBooks: [],               // names of the per-chat lorebooks this extension made
    activation: ACTIVATION.VECTOR,
    entryTemplate: DEFAULT_ENTRY_TEMPLATE,
    cardConstant: false,        // keyword mode: card characters' memories always on
    markVectorized: false,      // keyword mode: let ST's Vector Storage pick entries too
    wiPosition: 4,              // 0 before char defs, 1 after, 4 at depth
    wiDepth: 4,
    wiRole: 0,
    wiOrder: 100,
    knownContextCount: 15,      // memories per character shown to the extractor
    consolidate: true,
    consolidateThreshold: 60,
    consolidateCount: 20,
    mergeDates: 'gap',          // 'gap': no merging across a gap in dates; 'same': only memories with the same date

    // Vectorization
    vecSource: Vec.VEC_SOURCE.ST_LOCAL,
    vecOllamaUrl: 'http://localhost:11434',
    vecOllamaModel: 'nomic-embed-text',
    vecOpenaiUrl: 'https://api.openai.com/v1',
    vecOpenaiKey: '',
    vecOpenaiModel: 'text-embedding-3-small',
    vecTopK: 8,
    vecThreshold: 0.25,
    vecQueryMessages: 3,
    vecRecentAlways: 3,
    vecIncludeNpcs: true,
    vecNpcTopK: 3,
    injectPosition: 'in_chat',
    injectDepth: 4,
    injectRole: 'system',
    injectTemplate: DEFAULT_INJECT_TEMPLATE,
    injectWrapper: DEFAULT_INJECT_WRAPPER,
    injectReminderOn: true,
    injectReminder: DEFAULT_INJECT_REMINDER,

    // Smart recall (no embeddings)
    smartWeightRelevance: 1.0,
    smartWeightEntities: 0.8,
    smartWeightThread: 0.6,
    smartWeightImportance: 0.5,
    smartWeightRecency: 0.3,
    smartHalfLife: 25,          // memories until the recency bonus halves
    threadWindow: 2,            // recent batches whose storylines count as active
    alwaysImportance: 9,        // always recall memories rated this high (0 = off)
    alwaysMax: 4,

    // Overview per character
    digestEnabled: true,
    digestMinMemories: 8,
    digestEvery: 12,            // new memories before the overview is rewritten
    digestWords: 200,
    digestPrompt: DEFAULT_DIGEST_PROMPT,

    // Memory list
    browserView: 'character',   // 'character' (grouped) or 'flat' (everyone, in story order)

    // In-story dates
    dateCarryForward: false,
    modelDates: false,          // the memory model dates new memories from what the passage says
    browserSort: 'story',       // 'story' or 'date': how the memory list is ordered    // new memories take the latest in-story date before them

    // Storylines
    offerRegroup: true,         // after a whole-chat read, offer to regroup by storyline
    regroupChunk: 60,           // memories per regroup request
    regroupPrompt: DEFAULT_REGROUP_PROMPT,
    threadSummaryWords: 250,
    threadSummaryPrompt: DEFAULT_THREAD_SUMMARY_PROMPT,

    // LLM connection (same keys as Summaryception's connectionutil)
    connectionSource: SOURCE.DEFAULT,
    connectionProfileId: '',
    ollamaUrl: 'http://localhost:11434',
    ollamaModel: '',
    openaiUrl: '',
    openaiKey: '',
    openaiModel: '',
    openaiMaxTokens: 0,
    summarizerResponseLength: 0,
    memoryThinking: 'default',  // memory model thinking: default (send nothing), off, low, medium, high, xhigh
    reasoningTags: '',          // extra thinking tags to remove from the memory model's replies, comma-separated
    requestTimeoutSeconds: 180,

    // Prompts
    systemPrompt: DEFAULT_SYSTEM_PROMPT,
    extractPrompt: DEFAULT_EXTRACT_PROMPT,
    consolidatePrompt: DEFAULT_CONSOLIDATE_PROMPT,
});

function getSettings() {
    const { extensionSettings } = SillyTavern.getContext();
    if (!extensionSettings[MODULE]) extensionSettings[MODULE] = structuredClone(defaultSettings);
    const s = extensionSettings[MODULE];
    for (const k of Object.keys(defaultSettings)) {
        if (s[k] === undefined) s[k] = structuredClone(defaultSettings[k]);
    }
    // Settings saved with an older default prompt move to the new default.
    if (s.extractPrompt === LEGACY_EXTRACT_PROMPT_V1 || s.extractPrompt === LEGACY_EXTRACT_PROMPT_V2) s.extractPrompt = DEFAULT_EXTRACT_PROMPT;
    if (s.consolidatePrompt === LEGACY_CONSOLIDATE_PROMPT_V1 || s.consolidatePrompt === LEGACY_CONSOLIDATE_PROMPT_V2) s.consolidatePrompt = DEFAULT_CONSOLIDATE_PROMPT;
    if (s.injectTemplate === LEGACY_INJECT_TEMPLATE_V1 || s.injectTemplate === LEGACY_INJECT_TEMPLATE_V2) s.injectTemplate = DEFAULT_INJECT_TEMPLATE;
    if (s.regroupPrompt === LEGACY_REGROUP_PROMPT_V1) s.regroupPrompt = DEFAULT_REGROUP_PROMPT;
    if (s.systemPrompt === LEGACY_SYSTEM_PROMPT_V1) s.systemPrompt = DEFAULT_SYSTEM_PROMPT;
    // The backlog question moved from more than 20 replies to more than 15 (2.6.1), once.
    if (!s.backlogPromptMoved) { if (Number(s.backlogPromptTurns) === 20) s.backlogPromptTurns = 15; s.backlogPromptMoved = true; }
    if (!Array.isArray(s.excludedCards)) s.excludedCards = [];
    if (!Array.isArray(s.ownBooks)) s.ownBooks = [];
    return s;
}

function saveSettings() {
    SillyTavern.getContext().saveSettingsDebounced();
}

// ─── Logging & toasts ────────────────────────────────────────────────

function log(...args) {
    if (getSettings().debug) console.log(LOG, ...args);
}

function notify(level, msg, opts = {}) {
    if (getSettings().quiet && (level === 'info' || level === 'success')) return;
    toastr[level](msg, TITLE, opts);
}

const sleep = (ms) => new Promise(r => setTimeout(r, ms));

function escapeHtml(t) {
    return String(t ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', '\'': '&#39;' }[c]));
}

function newId() {
    const ctx = SillyTavern.getContext();
    return ctx.uuidv4 ? ctx.uuidv4() : `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

function fill(template, vars) {
    return String(template).replace(/\{\{(\w+)\}\}/g, (m, k) => (k in vars ? String(vars[k]) : m));
}

// ─── Chat store (chat metadata) ──────────────────────────────────────
//
// { v, chatId, bookName, batches: [{ id, start, end, hashes, created }],
//   skipBefore, backlog }
// Batches are the chat ranges already read. Each keeps a hash per message, so
// after a deletion or branch the ranges can be found again, and a batch whose
// messages were edited, swiped or deleted is undone and read again.

function hasChat() {
    const ctx = SillyTavern.getContext();
    return !!ctx.getCurrentChatId?.() && (ctx.groupId || ctx.characterId !== undefined);
}

function currentChatId() {
    try { return SillyTavern.getContext().getCurrentChatId?.() ?? null; } catch { return null; }
}

function getStore() {
    if (!hasChat()) return null;
    const { chatMetadata } = SillyTavern.getContext();
    if (!chatMetadata[MODULE] || chatMetadata[MODULE].v !== STORE_VERSION) {
        chatMetadata[MODULE] = { v: STORE_VERSION, chatId: currentChatId(), bookName: '', batches: [], skipBefore: 0, backlog: 'ask' };
    }
    const st = chatMetadata[MODULE];
    if (!Array.isArray(st.batches)) st.batches = [];
    return st;
}

async function saveStore() {
    invalidateOrder();
    await SillyTavern.getContext().saveMetadata();
}

// ─── Messages ────────────────────────────────────────────────────────

function isStory(m) {
    if (!m || typeof m.mes !== 'string') return false;
    if (!m.is_system) return true;
    if (m.extra?.sc_ghosted) return true;   // hidden by Summaryception: still story
    if (!getSettings().includeHidden) return false;
    return !m.extra?.type || m.extra.type === 'narrator';
}

function isReply(m) {
    return isStory(m) && !m.is_user;
}

function msgHash(m) {
    return Vec.hashText(`${m?.name ?? ''}\u0000${m?.mes ?? ''}`);
}

function buildPassage(chat, start, end) {
    const lines = [];
    for (let i = start; i <= end; i++) {
        const m = chat[i];
        if (!isStory(m) || !m.mes.trim()) continue;
        lines.push(`${m.name || (m.is_user ? 'User' : 'Character')}: ${m.mes.trim()}`);
    }
    return lines.join('\n\n');
}

// ─── Cast ────────────────────────────────────────────────────────────

function avatarBase(avatar) {
    return String(avatar || '').replace(/\.[^/.]+$/, '');
}

/** Character cards in this chat: [{ key, name, filter, kind }] */
function getCards() {
    const ctx = SillyTavern.getContext();
    let list = [];
    if (ctx.groupId) {
        const g = ctx.groups?.find(x => x.id === ctx.groupId);
        list = (g?.members || []).map(av => ctx.characters.find(c => c.avatar === av)).filter(Boolean);
    } else if (ctx.characterId !== undefined && ctx.characters[ctx.characterId]) {
        list = [ctx.characters[ctx.characterId]];
    }
    return list.map(cardInfo);
}

function cardInfo(c) {
    const filter = avatarBase(c.avatar);
    return { key: `card:${filter}`, name: c.name, filter, kind: KIND.CARD, excluded: getSettings().excludedCards.includes(filter) };
}

function userName() {
    return SillyTavern.getContext().name1 || 'User';
}

function norm(name) {
    return String(name || '').toLowerCase().normalize('NFKD').replace(/[̀-ͯ]/g, '').replace(/[^\p{L}\p{N} '-]/gu, '').replace(/\s+/g, ' ').trim();
}

/** Character the speaking slot belongs to right now (solo or drafted group member). */
let draftedChId = null;
function currentSpeakerCard() {
    const ctx = SillyTavern.getContext();
    const chId = ctx.groupId && draftedChId !== null ? draftedChId : ctx.characterId;
    const c = ctx.characters?.[chId];
    return c ? cardInfo(c) : null;
}

// ─── Lorebook ────────────────────────────────────────────────────────

function sanitizeBookName(name) {
    return String(name).replace(/[\\/:*?"<>|]/g, '_').replace(/\s+/g, ' ').trim().slice(0, 150);
}

function intendedBookName() {
    const s = getSettings();
    if (s.bookMode === 'fixed') return sanitizeBookName(s.fixedBookName || defaultSettings.fixedBookName);
    return sanitizeBookName(`${s.bookPrefix || ''}${currentChatId()}`);
}

/** True if World Info can be handed extra entries (SillyTavern's WORLDINFO_ENTRIES_LOADED event). */
function canAddLore() {
    const ctx = SillyTavern.getContext();
    return !!(ctx.eventTypes || ctx.event_types)?.WORLDINFO_ENTRIES_LOADED;
}

/**
 * Whether the memory lorebook takes the chat's one chat-lorebook slot. Off by default:
 * World Info is then handed the memory entries itself (see addMemoryLore), and the slot
 * stays free for the user's own chat lorebook. SillyTavern without that event uses the slot.
 */
function usesChatSlot() {
    return !!getSettings().useChatSlot || !canAddLore();
}

/** A lorebook this extension made for memories: a per-chat one, or the shared one. */
function isMemoryBook(name) {
    if (!name) return false;
    const s = getSettings();
    return isOwnBook(name) || name === intendedBookName()
        || name === sanitizeBookName(s.fixedBookName || defaultSettings.fixedBookName);
}

/**
 * Put the memory lorebook where World Info reads it. With the slot: link it as the chat
 * lorebook (force: also in place of another memory lorebook, such as the one a branch
 * was copied from; never in place of the user's own). Without: take a memory lorebook
 * out of the slot, so the user's own chat lorebook can go there.
 */
async function placeBook(name, { force = false } = {}) {
    const bound = Lore.chatBoundBook();
    try {
        if (usesChatSlot()) {
            if (!bound || !Lore.bookExists(bound) || (force && bound !== name && isMemoryBook(bound))) await Lore.bindToChat(name);
        } else if (bound && isMemoryBook(bound)) {
            await Lore.unbindFromChat(bound);
            log(`Took "${bound}" out of the chat lorebook slot; World Info is handed its entries directly.`);
        }
    } catch (e) {
        console.warn(LOG, 'Could not link or unlink the chat lorebook:', e);
    }
}

/**
 * World Info is about to scan: add this chat's memory entries to its chat lore, unless
 * the memory lorebook is linked already (chat, global, character or persona), so nothing
 * is sent twice. They are scanned like any linked lorebook's entries. This also covers
 * "link as the chat lorebook" being on while the slot holds the user's own lorebook.
 */
async function addMemoryLore(lists) {
    try {
        if (!lists || !Array.isArray(lists.chatLore)) return;
        const name = SillyTavern.getContext().chatMetadata?.[MODULE]?.bookName;
        if (!name || !Lore.bookExists(name) || Lore.chatBoundBook() === name) return;
        const linked = ['globalLore', 'characterLore', 'chatLore', 'personaLore']
            .some(k => Array.isArray(lists[k]) && lists[k].some(e => e?.world === name));
        if (linked) return;
        const data = await Lore.loadBook(name);
        for (const entry of Object.values(data?.entries || {})) {
            const { uid, ...rest } = entry;
            lists.chatLore.push({ uid, world: name, ...rest });
        }
    } catch (e) {
        console.warn(LOG, 'Could not add the memory entries to World Info:', e);
    }
}

/**
 * The lorebook this chat writes to, created on first use. Without the chat slot it is
 * always the extension's own lorebook. With the slot, it is bound to the chat; if the chat
 * already has a different chat lorebook, memories go into that one, since a chat can only have one.
 */
async function ensureChatBook() {
    const store = getStore();
    if (!store) return null;
    if (store.bookName && Lore.bookExists(store.bookName)) {
        await placeBook(store.bookName, { force: true });
        return store.bookName;
    }
    const bound = Lore.chatBoundBook();
    const slot = usesChatSlot();
    let name = slot && bound && Lore.bookExists(bound) ? bound : intendedBookName();
    await Lore.ensureBook(name);
    if (getSettings().bookMode !== 'fixed' && name === intendedBookName()) rememberOwnBook(name);
    store.bookName = name;
    await placeBook(name);
    await saveStore();
    log('Using lorebook', name);
    return name;
}

/**
 * A branched or duplicated chat carries its parent's metadata (and its lorebook
 * binding). Give it its own copy of the book so the two timelines don't mix.
 */
const forkFailNoticed = new Set();   // chats already told that their copy failed

async function forkIfCopied() {
    const store = getStore();
    if (!store) return;
    const id = currentChatId();
    if (!store.chatId) { store.chatId = id; await saveStore(); return; }

    const s = getSettings();
    const oldId = store.chatId;
    const oldBook = store.bookName;
    const newBook = intendedBookName();
    // A lorebook this extension made for another chat (the one this was branched from,
    // or this chat before it was renamed). Checked on every open, not only when the
    // chat id changes, so a branch whose copy failed before is put right later.
    const otherChatsBook = s.bookMode !== 'fixed' && !!oldBook && oldBook !== newBook && Lore.bookExists(oldBook)
        && (oldBook === sanitizeBookName(`${s.bookPrefix || ''}${oldId}`) || isOwnBook(oldBook));
    if (store.chatId === id && !otherChatsBook) return;

    if (!otherChatsBook) {
        // Shared or fixed lorebook: undoing batches here must not delete the other chat's memories.
        store.chatId = id;
        if (oldBook) store.sharedFork = true;
        await saveStore();
        return;
    }

    // Copy first, and only move this chat to the copy once it is saved. Until then the
    // memories are left alone, so nothing is ever removed from the other chat's lorebook.
    try {
        const existing = Lore.bookExists(newBook) ? await Lore.loadBook(newBook) : null;
        if (!existing || !ourEntries(existing).length) await Lore.copyBook(oldBook, newBook);
        const copy = await Lore.loadBook(newBook);
        if (!copy || (ourEntries(await Lore.loadBook(oldBook)).length && !ourEntries(copy).length)) throw new Error('the copy could not be read back');
    } catch (e) {
        console.error(LOG, `Could not copy "${oldBook}" to "${newBook}":`, e);
        store.sharedFork = true;
        if (forkFailNoticed.has(id)) return;
        forkFailNoticed.add(id);
        notify('error', `This chat uses the memories of another chat, and copying them for it failed: ${e?.message || e}. Its memories are left alone; it is tried again next time the chat opens.`, { timeOut: 10000 });
        return;
    }
    log(`Fork: ${oldId} -> ${id}, copied "${oldBook}" to "${newBook}"`);
    rememberOwnBook(newBook);
    store.chatId = id;
    store.bookName = newBook;
    delete store.sharedFork;
    await placeBook(newBook, { force: true });
    // A branch from an earlier message: memories from after it are removed from the copy.
    store.trimAfterEnd = true;
    await saveStore();
    notify('info', `This chat now has its own memories: copied them to "${newBook}".`);
}

/** All memory entries this extension wrote in a book. */
function ourEntries(data) {
    return Object.values(data?.entries || {}).filter(e => e?.memClusters?.charKey && !e.memClusters.digest);
}

/** Overview entries (one per character at most). */
function digestEntries(data) {
    return Object.values(data?.entries || {}).filter(e => e?.memClusters?.digest);
}

function digestFor(data, charKey) {
    return digestEntries(data).find(e => e.memClusters.charKey === charKey) || null;
}

// ─── Shared memories ─────────────────────────────────────────────────
//
// A memory several characters share (they were all there) is kept as one copy
// per character, so recall, merging and overviews stay per character. The
// copies carry the same `share` id: an edit to one is made to all of them.

/** The other copies of a shared memory. */
function shareMates(data, e) {
    const id = e?.memClusters?.share;
    if (!id) return [];
    return ourEntries(data).filter(x => x.uid !== e.uid && x.memClusters.share === id);
}

/** Drop a character's overview (unless you wrote it) so it is rewritten from their memories. */
function dropDigest(data, charKey) {
    for (const dg of digestEntries(data)) if (dg.memClusters.charKey === charKey && !dg.memClusters.edited) delete data.entries[dg.uid];
}

function memoryComment(name, text) {
    return `🧠 ${name}: ${text.length > TUNING.commentPreview ? text.slice(0, TUNING.commentPreview) + '…' : text}`;
}

/** Give an entry its keyword fields for its character (cards: keywords; others: their name, then keywords). */
function setEntryKeys(e, c, keys) {
    if (c.kind === KIND.CARD) {
        e.key = [...keys]; e.keysecondary = [];
        e.characterFilter = { isExclude: false, names: [c.filter || c.key.replace(/^card:/, '')], tags: [] };
    } else {
        e.key = namesOf(c); e.keysecondary = [...keys];
        delete e.characterFilter;
    }
}

/** A linked copy of memory entry e for character c: same words, date, storyline and place in the story. */
function copyForCharacter(e, c, share) {
    const copy = structuredClone(e);
    delete copy.uid;
    delete copy.displayIndex;
    const m = copy.memClusters;
    const memory = entryMemory(e);
    Object.assign(m, { id: newId(), charKey: c.key, character: c.name, kind: c.kind, memory, share, edited: true, editedAt: Date.now() });
    delete m.pinned;
    copy.content = renderContent(c.name, memory, m.date);
    copy.comment = memoryComment(c.name, memory);
    setEntryKeys(copy, c, m.keys || []);
    copy.constant = c.kind === KIND.CARD && !!getSettings().cardConstant;
    return copy;
}

/**
 * Make the shared-with list of memory entry e match `keys` (character keys, not e's own):
 * a copy is added for each new one (or an existing identical memory is linked), and the
 * copy of each one taken off is deleted. Returns who was added and removed.
 */
async function applySharing(data, e, keys, castMap) {
    const m = e.memClusters;
    const have = new Map(shareMates(data, e).map(x => [x.memClusters.charKey, x]));
    const out = { added: [], removed: [], touched: new Set() };
    for (const [key, x] of have) {
        if (keys.has(key)) continue;
        delete data.entries[x.uid];
        dropDigest(data, key);
        out.removed.push(x.memClusters.character);
        out.touched.add(key);
    }
    const toAdd = [...keys].filter(k => k !== m.charKey && !have.has(k) && castMap.has(k));
    if (toAdd.length && !m.share) m.share = newId();
    for (const key of toAdd) {
        const c = castMap.get(key);
        const same = ourEntries(data).find(x => x.memClusters.charKey === key && norm(entryMemory(x)) === norm(entryMemory(e)));
        if (same) same.memClusters.share = m.share;
        else await Lore.addEntry(data, copyForCharacter(e, c, m.share));
        dropDigest(data, key);
        out.added.push(c.name);
        out.touched.add(key);
    }
    if (!shareMates(data, e).length) delete m.share;
    return out;
}

/** After e was edited: make the same change to the other copies of a shared memory. Returns the characters changed. */
function syncMates(data, e) {
    const m = e.memClusters;
    const memory = entryMemory(e);
    const touched = new Set();
    for (const x of shareMates(data, e)) {
        const xm = x.memClusters;
        const textChanged = norm(entryMemory(x)) !== norm(memory);
        Object.assign(xm, { memory, importance: m.importance, thread: m.thread, keys: [...(m.keys || [])] });
        if (m.threadLocked) xm.threadLocked = true;
        if (m.edited) { xm.edited = true; xm.editedAt = m.editedAt || Date.now(); }
        if (m.date) xm.date = m.date; else delete xm.date;
        if (m.dateGuess) xm.dateGuess = true; else delete xm.dateGuess;
        x.content = renderContent(xm.character, memory, xm.date);
        x.comment = memoryComment(xm.character, memory);
        setEntryKeys(x, { key: xm.charKey, name: xm.character, kind: xm.kind, filter: x.characterFilter?.names?.[0] }, xm.keys);
        if (textChanged) dropDigest(data, xm.charKey);
        touched.add(xm.charKey);
    }
    return touched;
}

/** The "Shared with" boxes of the edit and add forms. */
function shareFieldHtml(cast, ownerKey, sharedKeys = new Set()) {
    const others = cast.filter(c => c.key !== ownerKey);
    if (!others.length) return '';
    return `<div class="mc-edit-share" title="Characters who were there too and remember this the same way. Each gets their own copy; an edit to one is made to all. Untick someone to take it out of their memories.">
        <small>Shared with</small>
        <div class="mc-edit-share-list">${others.map(c => `<label class="checkbox_label"><input type="checkbox" class="mc-edit-share-box" value="${escapeHtml(c.key)}" ${sharedKeys.has(c.key) ? 'checked' : ''}> <span>${escapeHtml(c.name)}</span></label>`).join('')}</div>
    </div>`;
}

function readShareBoxes(f) {
    return new Set(f.find('.mc-edit-share-box:checked').map((_, x) => x.value).get());
}

/** Share id -> names of the characters holding a copy; filled while the list is drawn. */
let shareIndex = new Map();

function renderDigest(character, text) {
    return `[What ${character} knows overall] ${text}`;
}

/** Overview text, or the content if edited by hand. */
function digestText(e) {
    const m = e.memClusters;
    return e.content === renderDigest(m.character, m.text) || !e.content ? m.text : e.content;
}

/** When a memory was added (or a merged entry's oldest source): used to tell when an overview is due. */
function timeKey(e) {
    const m = e.memClusters;
    if (m.sources?.length) return m.sources.reduce((min, x) => Math.min(min, x.created || Infinity), Infinity);
    return m.created || e.uid;
}

// ─── Story order ─────────────────────────────────────────────────────
//
// Memories are ordered by where they happen in the chat, not by when they were
// saved (a re-read older message would otherwise land at the end). A memory is
// anchored to a read batch, whose position is kept up to date as messages are
// deleted, plus a fraction inside that batch: its place in the model's list,
// or where you moved it. Without a batch it falls back to a stored position.

const POS = '__pos';
const LAST_FRAC = 0.999;
let startsCache = null;

function invalidateOrder() { startsCache = null; }

/** batch id -> current first message index */
function batchStarts() {
    const list = getStore()?.batches || [];
    if (startsCache && startsCache.list === list && startsCache.len === list.length) return startsCache.map;
    const map = new Map(list.map(b => [b.id, b.start]));
    startsCache = { list, len: list.length, map };
    return map;
}

function fracOf(m) {
    if (Number.isFinite(m.frac)) return m.frac;
    if (Number.isFinite(m.seq)) return Math.min(0.99, (m.seq + 1) / 200);
    return 0.5;
}

/** Place of a memory or merged source: { anchor, frac, key }. */
function placeOf(m, starts = batchStarts()) {
    const anchor = m.anchor ?? m.batchId;
    if (anchor != null && anchor !== POS && starts.has(anchor)) {
        const frac = fracOf(m);
        return { anchor, frac, key: starts.get(anchor) + frac };
    }
    const pos = Number.isFinite(m.pos) ? m.pos : Number.MAX_SAFE_INTEGER;
    return { anchor: POS, frac: pos, key: pos };
}

/** Place of an entry; a merged entry sits where its earliest source did, unless you moved it. */
function entryPlace(e, starts = batchStarts()) {
    const m = e.memClusters;
    if (m.anchor == null && m.sources?.length) {
        let best = null;
        for (const src of m.sources) {
            const p = placeOf(src, starts);
            if (!best || p.key < best.key) best = p;
        }
        if (best && best.key < Number.MAX_SAFE_INTEGER) return best;
    }
    return placeOf(m, starts);
}

function storyKey(e, starts = batchStarts()) {
    return entryPlace(e, starts).key;
}

function byStoryOrder(a, b) {
    const starts = batchStarts();
    return storyKey(a, starts) - storyKey(b, starts)
        || (a.memClusters.created || 0) - (b.memClusters.created || 0)
        || a.uid - b.uid;
}

/** Fix an entry at a place (and keep its absolute position as a fallback). */
function setPlace(m, place, starts = batchStarts()) {
    if (place.anchor === POS) {
        m.anchor = POS;
        delete m.frac;
        m.pos = place.frac;
    } else {
        m.anchor = place.anchor;
        m.frac = place.frac;
        m.pos = (starts.get(place.anchor) ?? 0) + place.frac;
    }
}

/** A place strictly after `a` and before `b` (either may be missing). */
function placeBetween(a, b, starts = batchStarts()) {
    if (a) {
        if (a.anchor === POS) return { anchor: POS, frac: b ? (a.key + b.key) / 2 : a.key + 1 };
        const upper = Math.min(b ? b.key : Infinity, starts.get(a.anchor) + 1);
        return { anchor: a.anchor, frac: a.frac + (upper - a.key) / 2 };
    }
    if (b) {
        if (b.anchor === POS) return { anchor: POS, frac: b.key - 1 };
        return { anchor: b.anchor, frac: b.frac / 2 };
    }
    return null;
}

/** Make the keys of a list strictly increasing, nudging only entries that tie with the one before. */
function settleOrder(list, starts = batchStarts()) {
    let prev = null;
    for (const e of list) {
        let p = entryPlace(e, starts);
        if (prev && p.key <= prev.key) {
            const frac = prev.anchor === POS ? prev.frac + 0.001 : prev.frac + (1 - prev.frac) / 64;
            setPlace(e.memClusters, { anchor: prev.anchor, frac }, starts);
            p = entryPlace(e, starts);
        }
        prev = p;
    }
}

/** Memory text of an entry: the stored memory, or the content if edited by hand. */
function entryMemory(e) {
    const meta = e.memClusters;
    if (!e.content) return meta.memory;
    if (e.content === renderContent(meta.character, meta.memory, meta.date)) return meta.memory;
    if (meta.date && e.content === renderContent(meta.character, meta.memory)) return meta.memory;   // not re-rendered yet
    return e.content;
}

/** Lorebook entry text. The in-story date goes in front of the memory unless the template places {{date}} itself. */
function renderContent(character, memory, date = '') {
    const template = getSettings().entryTemplate || DEFAULT_ENTRY_TEMPLATE;
    const shown = date && !template.includes('{{date}}') ? `[${date}] ${memory}` : memory;
    return fill(template, { character, memory: shown, char: character, date: date || '' });
}

/** In-story date as stored: trimmed, one line, at most 60 characters. */
function cleanDate(v) {
    return String(v ?? '').replace(/\s+/g, ' ').trim().slice(0, 60);
}

/** Memory text as the model sees it: with its in-story date in front, if it has one. */
function datedMemory(e) {
    const d = e.memClusters.date;
    const text = entryMemory(e);
    return d && !text.startsWith(`[${d}]`) ? `[${d}] ${text}` : text;
}

/** Date for a merged entry: the one date, or "first – last". */
function dateSpan(dates) {
    const list = dates.filter(Boolean);
    if (!list.length) return '';
    const first = list[0].split(' – ')[0];
    const last = list[list.length - 1].split(' – ').pop();
    return cleanDate(first === last ? first : `${first} – ${last}`);
}

function entryKeys(c, keys, memory) {
    let clean = (Array.isArray(keys) ? keys : [])
        .map(k => String(k).trim())
        .filter(k => k && k.length <= 40)
        .slice(0, TUNING.maxKeys);
    if (!clean.length) {
        clean = [...new Set((memory.match(/\b[A-Z][\p{L}'-]{2,}\b/gu) || []))].slice(0, TUNING.maxKeys);
    }
    if (!clean.length) clean = [c.name];
    return clean;
}

function cleanEntities(list) {
    return (Array.isArray(list) ? list : [])
        .map(x => (typeof x === 'string' ? { name: x, aliases: [] } : x))
        .filter(x => x && typeof x.name === 'string' && x.name.trim())
        .map(x => ({
            name: x.name.trim().slice(0, 60),
            aliases: (Array.isArray(x.aliases) ? x.aliases : []).map(a => String(a).trim()).filter(a => a && a.length <= 60).slice(0, 5),
        }))
        .slice(0, TUNING.maxEntities);
}

function clampImportance(v) {
    const n = Math.round(Number(v));
    return Number.isFinite(n) ? Math.min(10, Math.max(1, n)) : 5;
}

function entryFields(c, mem, batchId, extraMeta = {}) {
    const s = getSettings();
    const memory = String(mem.memory).trim();
    const date = cleanDate(mem.date);
    const keys = entryKeys(c, mem.keys, memory);
    const isCard = c.kind === KIND.CARD;
    const fields = {
        comment: `🧠 ${c.name}: ${memory.length > TUNING.commentPreview ? memory.slice(0, TUNING.commentPreview) + '…' : memory}`,
        content: renderContent(c.name, memory, date),
        key: isCard ? keys : namesOf(c),
        keysecondary: isCard ? [] : keys,
        selective: true,
        selectiveLogic: 0,
        constant: !!mem.pinned || (isCard && !!s.cardConstant),
        vectorized: !!s.markVectorized,
        disable: s.activation !== ACTIVATION.KEYWORD,
        position: Number(s.wiPosition),
        depth: Number(s.wiDepth),
        role: Number(s.wiRole),
        order: Number(s.wiOrder),
        excludeRecursion: true,
        preventRecursion: true,
        addMemo: true,
        memClusters: {
            id: newId(),
            batchId,
            charKey: c.key,
            character: c.name,
            kind: c.kind,
            how: ['experienced', 'witnessed', 'told'].includes(mem.how) ? mem.how : 'experienced',
            source: mem.source ? String(mem.source).slice(0, 60) : '',
            memory,
            keys,
            importance: clampImportance(mem.importance),
            thread: typeof mem.thread === 'string' ? mem.thread.trim().slice(0, 60) : '',
            entities: cleanEntities(mem.entities),
            ...(date ? { date } : {}),
            ...(date && mem.dateGuess ? { dateGuess: true } : {}),
            ...(mem.pinned ? { pinned: true } : {}),
            created: Date.now(),
            ...extraMeta,
        },
    };
    if (isCard) fields.characterFilter = { isExclude: false, names: [c.filter], tags: [] };
    return fields;
}

/** Bring every entry in line with the current activation settings. */
async function applyActivationSettings() {
    const store = getStore();
    if (!store?.bookName || !Lore.bookExists(store.bookName)) return;
    const s = getSettings();
    await Lore.mutateBook(store.bookName, (data) => {
        for (const e of [...ourEntries(data), ...digestEntries(data)]) {
            e.disable = s.activation !== ACTIVATION.KEYWORD || (!!e.memClusters.digest && !s.digestEnabled);
            e.vectorized = !e.memClusters.digest && !!s.markVectorized;
            if (e.memClusters.digest) e.constant = true;
            else e.constant = !!e.memClusters.pinned || (e.memClusters.kind === KIND.CARD && !!s.cardConstant);
            e.position = Number(s.wiPosition);
            e.depth = Number(s.wiDepth);
            e.role = Number(s.wiRole);
            e.order = Number(s.wiOrder);
        }
    });
    if (s.activation === ACTIVATION.KEYWORD) clearInjection();
}

// ─── LLM calls (retry + timeout, after Summaryception) ───────────────

let abortController = null;

class RequestTimeout extends Error {
    constructor(message, retryable) { super(message); this.name = 'RequestTimeout'; this.retryable = retryable; }
}

function isRetryable(err) {
    if (err instanceof RequestTimeout) return !!err.retryable;
    if (err?.name === 'ConnectionError' && typeof err.retryable === 'boolean') return err.retryable;
    const status = err?.status || err?.response?.status;
    if (status && TUNING.retryableStatuses.includes(status)) return true;
    const msg = String(err?.message || '').toLowerCase();
    return msg.includes('timeout') || msg.includes('network') || msg.includes('fetch') || msg.includes('empty response');
}

function snapshotPromptToggles() {
    const snap = new Map();
    try {
        const pm = SillyTavern.getContext().promptManager;
        for (const e of pm?.getPromptOrderEntries?.() || []) snap.set(e.identifier, e.enabled);
    } catch { /* not chat completion */ }
    return snap;
}

/**
 * Main API only: set SillyTavern's own Reasoning Effort (and "Request model reasoning")
 * for the length of a memory request, and give back what to restore. Chat Completion only;
 * the backend turns the level into each provider's setting.
 */
function applyMainThinking(level) {
    if (!level) return null;
    try {
        const ctx = SillyTavern.getContext();
        const cs = ctx.chatCompletionSettings;
        if (ctx.mainApi !== 'openai' || !cs) return null;
        const saved = { reasoning_effort: cs.reasoning_effort, show_thoughts: cs.show_thoughts };
        cs.reasoning_effort = level === 'off' ? 'min' : level;
        cs.show_thoughts = level !== 'off';
        return () => { cs.reasoning_effort = saved.reasoning_effort; cs.show_thoughts = saved.show_thoughts; };
    } catch { return null; }
}

function setPromptToggles(snap, enabled) {
    try {
        const pm = SillyTavern.getContext().promptManager;
        for (const e of pm?.getPromptOrderEntries?.() || []) {
            e.enabled = enabled === null ? (snap.has(e.identifier) ? snap.get(e.identifier) : e.enabled) : enabled;
        }
    } catch { /* not chat completion */ }
}

async function requestWithTimeout(s, systemPrompt, prompt, userSignal) {
    const source = s.connectionSource || SOURCE.DEFAULT;
    const seconds = Math.max(0, Number(s.requestTimeoutSeconds) || 0);
    const streamed = source === SOURCE.OPENAI;
    const cancellable = source !== SOURCE.DEFAULT;
    const retryable = cancellable && source !== SOURCE.OLLAMA;
    const attempt = new AbortController();
    let timer = null;
    let restart = null;
    let onAbort = null;

    const timeout = new Promise((_, reject) => {
        const fire = () => {
            reject(new RequestTimeout(`The memory model ${streamed ? 'sent nothing' : 'did not finish'} within ${seconds}s. Raise Request Timeout if your model is slow.`, retryable));
            attempt.abort();
        };
        const arm = () => { if (!seconds) return; clearTimeout(timer); timer = setTimeout(fire, seconds * 1000); };
        arm();
        restart = arm;
        onAbort = () => { clearTimeout(timer); attempt.abort(); reject(new Error(ABORTED)); };
        if (userSignal.aborted) onAbort(); else userSignal.addEventListener('abort', onAbort, { once: true });
    });

    try {
        return await Promise.race([
            sendSummarizerRequest(s, systemPrompt, prompt, {
                signal: cancellable ? attempt.signal : undefined,
                onActivity: streamed ? () => restart?.() : undefined,
            }),
            timeout,
        ]);
    } finally {
        clearTimeout(timer);
        userSignal.removeEventListener('abort', onAbort);
    }
}

const REASONING_NAMES = ['think', 'thinking', 'reasoning', 'thought'];
const REASONING_LITERALS = [['<|channel>thought', '<channel|>']];
const escapeRegex = (x) => x.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

/** SillyTavern's list of reasoning templates (Advanced Formatting > Reasoning), loaded once; kept live. */
let reasoningTemplates = [];
async function loadReasoningTemplates() {
    for (const path of ['/scripts/reasoning.js', new URL('../../../reasoning.js', import.meta.url).href]) {
        try {
            const mod = await import(path);
            if (Array.isArray(mod?.reasoning_templates)) { reasoningTemplates = mod.reasoning_templates; return; }
        } catch { /* try next */ }
    }
}

/** A tag name as written in the settings: brackets and slashes taken off. '' if it can't be a tag. */
function cleanTagName(n) {
    const x = String(n || '').trim().replace(/^<\/?\s*/, '').replace(/\s*\/?>$/, '').trim().toLowerCase();
    return x && !/[<>\s]/.test(x) ? x : '';
}

/** Every kind of thinking block to remove: the built-in tags, your extra tags, and the prefix/suffix
 *  of SillyTavern's current reasoning formatting and of every saved reasoning template. */
function reasoningKinds() {
    const names = new Set(REASONING_NAMES);
    for (const n of String(getSettings().reasoningTags || '').split(',')) {
        const x = cleanTagName(n);
        if (x) names.add(x);
    }
    const literals = [...REASONING_LITERALS];
    const addPair = (p, sfx) => {
        const prefix = String(p || '').trim(), suffix = String(sfx || '').trim();
        if (!prefix || !suffix) return;
        const tag = prefix.match(/^<([^\s<>/]+)>$/);
        if (tag && suffix.toLowerCase() === `</${tag[1].toLowerCase()}>`) names.add(tag[1].toLowerCase());
        else if (!literals.some(([a, b]) => a === prefix && b === suffix)) literals.push([prefix, suffix]);
    };
    try {
        const r = SillyTavern.getContext().powerUserSettings?.reasoning || {};
        addPair(r.prefix, r.suffix);
    } catch { /* no SillyTavern settings: built-ins only */ }
    for (const t of reasoningTemplates) addPair(t?.prefix, t?.suffix);
    return [
        ...[...names].map(n => ({ open: `<${escapeRegex(n)}(?:\\s[^<>]*)?>`, close: `<\\/\\s*${escapeRegex(n)}\\s*>` })),
        ...literals.map(([o, c]) => ({ open: escapeRegex(o), close: escapeRegex(c) })),
    ];
}

/**
 * Remove the model's thinking from a reply. Thinking tags can be nested
 * (a <think> inside a <think>), so this does not match them with a regex.
 * Each thinking tag is swapped for a placeholder element and everything else
 * is escaped as plain text; the browser's own HTML parser (DOMParser) then
 * builds the tree, which pairs nested tags correctly, and a breadth-first
 * walk removes every thinking element with all it contains. Reading the
 * text back gives the reply exactly as written, minus the thinking.
 */
function stripReasoning(text) {
    const raw = String(text || '');
    const kinds = reasoningKinds();
    const tokenRe = new RegExp(kinds.map(k => `(${k.open})|(${k.close})`).join('|'), 'giu');
    const tokens = [...raw.matchAll(tokenRe)];
    if (!tokens.length || typeof DOMParser === 'undefined') return raw.trim();

    const asText = (x) => x.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
    const tags = [];   // the original text of each closing tag, in case it closes nothing
    let html = '';
    let at = 0;
    for (const m of tokens) {
        const g = m.slice(1).findIndex(x => x !== undefined);
        const kind = g >> 1;
        const isClose = g % 2 === 1;
        html += asText(raw.slice(at, m.index));
        if (isClose) {
            // A marker goes in just before each closing tag. If the tag closes a thinking
            // block, the marker is removed with it; if it closes nothing (the reply only
            // mentions the tag), the marker is left and turned back into the tag's text.
            html += `<mc-tag data-i="${tags.length}"></mc-tag></mc-r${kind}>`;
            tags.push({ text: m[0], kind });
        } else {
            html += `<mc-r${kind}>`;
        }
        at = m.index + m[0].length;
    }
    html += asText(raw.slice(at));

    const parse = (h) => new DOMParser().parseFromString(`<text>${h}</text>`, 'text/html');
    let doc = parse(html);
    // The opening tag can sit in the prompt itself (a prefill), so the reply starts inside the
    // thinking and its first closing tag closes nothing. A reply that starts with its own opening
    // tag is not prefilled: a closing tag left over there is only quoted in the answer.
    const stray = doc.querySelector('text > mc-tag');
    const startsWithOpen = raw.slice(0, tokens[0].index).trim() === '' && tokens[0].slice(1).findIndex(x => x !== undefined) % 2 === 0;
    if (stray && !startsWithOpen) doc = parse(`<mc-r${tags[Number(stray.dataset.i)].kind}>${html}`);
    const root = doc.querySelector('text');
    if (!root) return raw.trim();
    const queue = [root];
    while (queue.length) {
        const node = queue.shift();
        for (const child of [...node.children]) {
            if (/^mc-r\d+$/.test(child.localName)) child.remove();
            else if (child.localName === 'mc-tag') child.replaceWith(doc.createTextNode(tags[Number(child.dataset.i)]?.text || ''));
            else queue.push(child);
        }
    }
    return root.textContent.trim();
}

/** Call the memory model; returns the raw text or '' on failure. */
async function callLLM(systemPrompt, prompt, { failMessage = '' } = {}) {
    const s = getSettings();
    const isDefault = !s.connectionSource || s.connectionSource === SOURCE.DEFAULT;
    const snap = isDefault ? snapshotPromptToggles() : null;
    if (isDefault) setPromptToggles(snap, false);
    const restoreThinking = isDefault ? applyMainThinking(thinkingLevel(s)) : null;

    abortController = new AbortController();
    const { signal } = abortController;
    let lastError = null;

    try {
        for (let attempt = 0; attempt <= TUNING.maxRetries; attempt++) {
            if (signal.aborted) throw new Error(ABORTED);
            try {
                const out = stripReasoning(await requestWithTimeout(s, systemPrompt, prompt, signal));
                if (!out) throw new Error('Empty response from memory model');
                log('LLM result:', out);
                return out;
            } catch (err) {
                lastError = err;
                if (signal.aborted || err?.message === ABORTED) throw new Error(ABORTED);
                if (!isRetryable(err) || attempt >= TUNING.maxRetries) break;
                const delay = Math.min(TUNING.retryBaseDelay * 2 ** attempt + Math.random() * TUNING.retryBaseDelay, TUNING.retryMaxDelay);
                console.warn(LOG, `Attempt ${attempt + 1} failed, retrying in ${(delay / 1000).toFixed(1)}s`, err?.message || err);
                notify('warning', `Memory model error (${err?.status || 'retrying'}). Retrying in ${(delay / 1000).toFixed(0)}s…`, { timeOut: delay });
                await new Promise((res) => {
                    const t = setTimeout(res, delay);
                    signal.addEventListener('abort', () => { clearTimeout(t); res(); }, { once: true });
                });
            }
        }
        console.error(LOG, 'Memory model failed:', lastError);
        toastr.error(failMessage ? `${failMessage} ${lastError?.message || lastError}` : `Memory update failed: ${lastError?.message || lastError}. It will be tried again on the next update.`, TITLE, { timeOut: 8000 });
        return '';
    } finally {
        abortController = null;
        if (isDefault) setPromptToggles(snap, null);
        restoreThinking?.();
    }
}

/** Parse loose JSON from a model reply. Returns the parsed value or null. */
// Tags that format text rather than hold thinking: never learned as thinking tags.
const FORMAT_TAGS = new Set(['b', 'i', 'u', 's', 'em', 'strong', 'p', 'br', 'div', 'span', 'font', 'small', 'big', 'sub', 'sup', 'q', 'code', 'pre', 'blockquote', 'ul', 'ol', 'li', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'hr', 'a', 'img', 'table', 'tr', 'td', 'th', 'details', 'summary', 'json', 'output', 'answer', 'response', 'result', 'memories']);

/**
 * A thinking tag the settings don't know, found in a reply that needs it gone:
 * the reply starts with <tag>…</tag> (or, for JSON, with text and a lone </tag>
 * when the opening tag was in the prompt) and the answer follows it. For JSON the
 * rest must then read as JSON. Returns the tag name, or ''.
 */
function unknownThinkingTag(text, json) {
    const t = String(text || '').trimStart();
    let name = '', rest = '';
    const open = t.match(/^<([^\s<>/!?][^\s<>/]*)(?:\s[^<>]*)?>/u);
    if (open) {
        name = open[1];
        const close = new RegExp(`<\\/\\s*${escapeRegex(name)}\\s*>`, 'giu');
        let last = null;
        for (const m of t.matchAll(close)) {
            last = m;
            const after = t.slice(m.index + m[0].length);
            if (json ? parseJsonText(after) !== null : after.trim()) break;
        }
        if (!last) return '';
        rest = t.slice(last.index + last[0].length);
    } else if (json) {
        const close = t.match(/<\/\s*([^\s<>/]+)\s*>/u);
        if (!close || !t.slice(0, close.index).trim()) return '';
        name = close[1];
        if (new RegExp(`<${escapeRegex(name)}[\\s>]`, 'iu').test(t.slice(0, close.index))) return '';
        rest = t.slice(close.index + close[0].length);
    } else return '';
    const key = cleanTagName(name);
    if (!key || FORMAT_TAGS.has(key)) return '';
    if (json ? parseJsonText(rest) === null : !rest.trim()) return '';
    return key;
}

/** Add a found thinking tag to "Extra thinking tags", so it is removed from now on. */
function learnThinkingTag(name) {
    const s = getSettings();
    const list = String(s.reasoningTags || '').split(',').map(x => x.trim()).filter(Boolean);
    if (list.some(x => cleanTagName(x) === name)) return;
    list.push(name);
    s.reasoningTags = list.join(', ');
    saveSettings();
    $('#mc_settings [data-setting="reasoningTags"]').val(s.reasoningTags);
    log(`Learned thinking tag <${name}>`);
    notify('info', `The memory model thinks in <${name}>…</${name}>. That is now removed from its replies (added to "Extra thinking tags").`, { timeOut: 8000 });
}

/** A reply with its thinking removed, learning a thinking tag the settings don't know yet. */
function cleanReply(raw, { json = false } = {}) {
    const text = stripReasoning(raw);
    const tag = unknownThinkingTag(text, json);
    if (!tag) return text;
    learnThinkingTag(tag);
    return stripReasoning(text);
}

function parseJsonLoose(raw) {
    return parseJsonText(cleanReply(raw, { json: true }));
}

/** Parse loose JSON from text that has no thinking in it. */
function parseJsonText(text) {
    let t = String(text || '').replace(/```(?:json)?/gi, '').trim();
    const first = t.search(/[[{]/);
    if (first === -1) return null;
    const open = t[first];
    const close = open === '{' ? '}' : ']';
    const last = t.lastIndexOf(close);
    if (last <= first) return null;
    t = t.slice(first, last + 1);
    const attempts = [
        t,
        t.replace(/[“”]/g, '"').replace(/[‘’]/g, '\''),
        t.replace(/[“”]/g, '"').replace(/,\s*([}\]])/g, '$1'),
    ];
    for (const a of attempts) {
        try { return JSON.parse(a); } catch { /* next */ }
    }
    return null;
}

function parseMemories(raw) {
    const v = parseJsonLoose(raw);
    if (v === null) return null;
    const list = Array.isArray(v) ? v : Array.isArray(v?.memories) ? v.memories : null;
    if (!list) return null;
    return list
        .filter(m => m && typeof m.memory === 'string' && m.memory.trim())
        .map(m => ({
            character: typeof m.character === 'string' ? m.character.trim() : '',
            sharedWith: (Array.isArray(m.shared_with) ? m.shared_with : typeof m.shared_with === 'string' ? m.shared_with.split(',') : [])
                .filter(x => typeof x === 'string' && x.trim()).map(x => x.trim()).slice(0, 20),
            how: String(m.how || '').toLowerCase().trim(),
            source: typeof m.source === 'string' ? m.source.trim() : '',
            memory: Smart.limitWords(m.memory.trim().replace(/\s+/g, ' '), TUNING.maxMemoryWords),
            keys: Array.isArray(m.keys) ? m.keys : (typeof m.keys === 'string' ? m.keys.split(',') : []),
            importance: m.importance,
            thread: typeof m.thread === 'string' ? m.thread : '',
            entities: m.entities,
            from: Array.isArray(m.from) ? m.from : [],
            date: typeof m.date === 'string' ? cleanDate(m.date) : '',
        }));
}

/** The storylines the extractor marked active in this passage. */
function parseActiveThreads(raw) {
    const v = parseJsonLoose(raw);
    const list = Array.isArray(v?.active_threads) ? v.active_threads : [];
    return [...new Set(list.filter(t => typeof t === 'string' && t.trim()).map(t => t.trim().slice(0, 60)))].slice(0, 8);
}

// ─── Memory extraction ───────────────────────────────────────────────

/** Characters known to this chat: cards, user (if tracked), NPCs already in the book. */
function knownCast(data) {
    const s = getSettings();
    const cast = new Map();
    const removed = removedKeys();
    for (const c of getCards()) if (!c.excluded && !removed.has(c.key)) cast.set(c.key, c);
    if (s.trackUser) {
        const u = userName();
        if (!removed.has(`user:${norm(u)}`)) cast.set(`user:${norm(u)}`, { key: `user:${norm(u)}`, name: u, kind: KIND.USER });
    }
    for (const c of getStore()?.addedChars || []) {
        if (!removed.has(c.key) && !cast.has(c.key)) cast.set(c.key, { key: c.key, name: c.name, kind: c.kind });
    }
    for (const e of ourEntries(data)) {
        const m = e.memClusters;
        if (m.kind === KIND.NPC && !cast.has(m.charKey) && !removed.has(m.charKey)) cast.set(m.charKey, { key: m.charKey, name: m.character, kind: KIND.NPC });
    }
    return cast;
}

/** Characters taken out of this chat's memories with "Remove": they get no new ones. */
function removedChars() {
    return getStore()?.removedChars || [];
}

function removedKeys() {
    return new Set(removedChars().map(r => r.key));
}

/** A name the memory model wrote that belongs to a removed character. */
function isRemovedName(n) {
    return removedChars().some(r => norm(r.name) === n || (r.kind === KIND.CARD && norm(r.name).split(' ')[0] === n));
}

// ─── Other names of a character ──────────────────────────────────────
//
// When the memory model splits one character in two ("Gorin" and "the captain"),
// combining them keeps the second name in store.aliases: { name, to: { key, name,
// kind, filter } }. The model is told about it, and a memory written under that
// name goes to the character it belongs to, also when messages are read again.

function aliasList() {
    return getStore()?.aliases || [];
}

function findAlias(n) {
    return aliasList().find(a => norm(a.name) === n) || null;
}

/** A character's name, then the other names it goes by in this chat. */
function namesOf(c) {
    return [c.name, ...aliasList().filter(a => a.to.key === c.key).map(a => a.name)];
}

/** Is this character in the text, under any of its names? Other names count only in full. */
function isMentioned(text, c) {
    const [name, ...others] = namesOf(c);
    if (mentions(text, name)) return true;
    const found = Smart.makeMentionMatcher(text);
    return others.some(x => found(x));
}

/** The character another name belongs to, or null if it gets no memories now. */
function aliasTarget(alias, cast) {
    const { key, name, kind, filter } = alias.to;
    if (cast.has(key)) return cast.get(key);
    // A card that left the group or became a narrator, a persona that isn't tracked, or a removed character.
    if (kind !== KIND.NPC || removedKeys().has(key) || !getSettings().trackNpcs) return null;
    const c = { key, name, kind, ...(filter ? { filter } : {}) };
    cast.set(key, c);
    return c;
}

function resolveCharacter(name, cast) {
    const s = getSettings();
    const n = norm(name);
    // Another name you gave a character, unless a card in this chat has exactly that name.
    const alias = findAlias(n);
    if (alias && !getCards().some(c => norm(c.name) === n)) return aliasTarget(alias, cast);
    if (IGNORED_NAMES.has(n)) return null;
    // Narrator cards never get memories, even if the model names them.
    if (getCards().some(c => c.excluded && (norm(c.name) === n || norm(c.name).split(' ')[0] === n))) return null;
    // Removed from this chat: no new memories, even when messages are read again.
    if (isRemovedName(n)) return null;
    const list = [...cast.values()];
    let hit = list.find(c => norm(c.name) === n);
    if (!hit) hit = list.find(c => c.kind === KIND.CARD && norm(c.name).split(' ')[0] === n.split(' ')[0] && n.length > 2);
    if (hit) return hit;
    if (n === norm(userName())) return s.trackUser ? { key: `user:${n}`, name: userName(), kind: KIND.USER } : null;
    if (!s.trackNpcs || n.length > 40 || !/\p{L}/u.test(n)) return null;
    const c = { key: `npc:${n}`, name: name.trim(), kind: KIND.NPC };
    cast.set(c.key, c);
    return c;
}

/** Is this name (or its first word) in the text, as whole words? Uses the browser's word splitter, so it works without spaces too. */
function mentions(text, name) {
    const found = Smart.makeMentionMatcher(text);
    const first = Smart.words(name)[0] || '';
    return found(name) || (first.length > 2 && found(first));
}

/** What each relevant character already knows, for de-duplication. */
async function buildKnownBlock(cast, data, passage) {
    const s = getSettings();
    const n = Math.max(0, Number(s.knownContextCount) || 0);
    const entries = ourEntries(data);
    const blocks = [];
    for (const c of cast.values()) {
        if (c.kind !== KIND.CARD && !isMentioned(passage, c)) continue;
        const mine = entries.filter(e => e.memClusters.charKey === c.key).sort(byStoryOrder);
        let picked = mine.slice(-n);
        if (n && mine.length > n && s.activation === ACTIVATION.VECTOR && !catchUp) {
            try {
                const ranked = await Vec.rankItems(s, collectionKey(c.key), mine.map(e => ({ id: e.uid, text: entryMemory(e) })), passage.slice(-4000), Math.ceil(n / 2), 0);
                const ids = new Set([...ranked.map(r => r.id), ...mine.slice(-Math.floor(n / 2)).map(e => e.uid)]);
                picked = mine.filter(e => ids.has(e.uid));
            } catch (e) {
                log('Relevant-memory lookup failed, using recent ones:', e?.message);
            }
        } else if (n && mine.length > n) {
            const ranked = Smart.rankByText(mine.map(e => ({ id: e.uid, text: `${entryMemory(e)} ${(e.memClusters.keys || []).join(' ')}` })), passage, Math.ceil(n / 2));
            const ids = new Set([...ranked.map(r => r.id), ...mine.slice(-Math.floor(n / 2)).map(e => e.uid)]);
            picked = mine.filter(e => ids.has(e.uid));
        }
        const lines = picked.map(e => `- ${datedMemory(e)}`).join('\n') || '(nothing yet)';
        blocks.push(`### ${c.name}${c.kind === KIND.NPC ? ' (side character)' : ''}\n${lines}`);
    }
    return blocks.join('\n\n') || '(nothing yet)';
}

function castBlock(cast, passage) {
    const lines = [];
    const others = [];
    for (const c of cast.values()) {
        const [, ...also] = namesOf(c);
        const aka = also.length ? `; also called ${also.join(', ')}` : '';
        if (c.kind === KIND.CARD) lines.push(`- ${c.name} (main character${aka})`);
        else if (c.kind === KIND.USER) lines.push(`- ${c.name} (the user's character${aka})`);
        else if (isMentioned(passage, c)) lines.push(`- ${c.name} (side character${aka})`);
        else others.push(`- ${c.name} (side character, not named in this passage${aka})`);
    }
    // Listed too, so the passage's "the captain" can be matched to someone already known.
    lines.push(...others.slice(-TUNING.castOthersMax));
    for (const c of getCards()) {
        if (c.excluded) lines.push(`- ${c.name} (narrator or storyteller; does not get memories)`);
    }
    for (const r of removedChars()) {
        if (r.kind !== KIND.NPC || mentions(passage, r.name)) lines.push(`- ${r.name} (does not get memories)`);
    }
    const userKey = `user:${norm(userName())}`;
    if (!cast.has(userKey) && !removedKeys().has(userKey)) lines.push(`- ${userName()} (the user's character; does not get memories)`);
    return lines.join('\n');
}

/** Storyline names already in use, most recent first, so the extractor reuses them. */
function existingThreads(data) {
    const store = getStore();
    const seen = new Map();
    const add = (t) => { const k = norm(t); if (k && !seen.has(k)) seen.set(k, t); };
    for (const b of [...(store?.batches || [])].sort((a, b) => b.end - a.end)) for (const t of b.activeThreads || []) add(t);
    for (const e of ourEntries(data).sort(byStoryOrder).reverse()) if (e.memClusters.thread) add(e.memClusters.thread);
    for (const t of Object.values(store?.threads || {})) add(t.name);
    return [...seen.values()].slice(0, TUNING.maxThreads);
}

function buildExtractPrompt(cast, known, passage, threads = []) {
    const s = getSettings();
    const user = userName();
    const npcRule = s.trackNpcs
        ? 'Other named characters who take part in the passage (side characters, NPCs) also get memories. If the passage calls someone from the cast by another name, such as a nickname, a title, a first name or a description, use their name from the cast: never make a second character for the same person. For someone new, use their name as written in the passage. Do not create memories for unnamed people or crowds.'
        : 'Only create memories for characters listed in the cast.';
    const userRule = s.trackUser
        ? `${user} is the user's character and also gets memories.`
        : `Do not create memories for ${user} (the user's character), but do record what others learn from ${user}.`;
    return fill(s.extractPrompt || DEFAULT_EXTRACT_PROMPT, {
        cast: castBlock(cast, passage),
        known,
        passage,
        threads: threads.length ? threads.map(t => `- ${t}`).join('\n') : '(none yet)',
        npc_rule: npcRule,
        user_rule: userRule,
        user,
        char: getCards()[0]?.name || '',
    });
}

/** Asks the memory model to date memories, in the story's own style. Added to the reading request. */
function modelDateBlock(data, start) {
    const entries = ourEntries(data);
    const dates = orderedDates(entries).slice(-TUNING.modelDateList);
    const latest = latestDateBefore(data, start);
    return `<in_story_dates>
${dates.length ? `Dates already used in this story, in order:\n${dates.map(d => `- ${d}`).join('\n')}` : 'No dates have been used in this story yet.'}
${latest ? `The latest date before new_passage: ${latest}` : 'No date is known before new_passage.'}
</in_story_dates>

Also give each memory a "date" field: when it happened in the story. Only use a date that new_passage states or clearly implies, counting on from the latest date before it (for example, "the next morning" after "Day 3, evening" is "Day 4, morning"; "later that night" keeps the day). Write it in the same style as the dates above and reuse one exactly when it is the same time. If new_passage gives no sign of when it happened, leave "date" empty. Never guess or invent a date.`;
}

function collectionKey(charKey) {
    const store = getStore();
    return `${store?.bookName || 'book'}__${charKey}`;
}

/**
 * Read one chat range and write the memories it produces.
 * Returns true on success (including "nothing new"), false on failure.
 */
async function processRange(start, end) {
    const ctx = SillyTavern.getContext();
    const chatId = currentChatId();
    const chat = ctx.chat;
    const store = getStore();
    const passage = buildPassage(chat, start, end);
    const batch = { id: newId(), start, end, hashes: chat.slice(start, end + 1).map(msgHash), created: Date.now() };

    if (!passage.trim()) {
        insertBatch(store, batch);
        await saveStore();
        return true;
    }

    const bookName = await ensureChatBook();
    const data = await Lore.loadBook(bookName);
    const cast = knownCast(data);
    const castBefore = new Set(cast.keys());
    const known = await buildKnownBlock(cast, data, passage);
    let prompt = buildExtractPrompt(cast, known, passage, existingThreads(data));
    if (getSettings().modelDates) prompt += '\n\n' + modelDateBlock(data, start);
    log('Extract prompt:', prompt);

    setStatus(`Reading messages ${start + 1}–${end + 1}…`);
    const raw = await callLLM(getSettings().systemPrompt || DEFAULT_SYSTEM_PROMPT, prompt);
    if (!raw) return false;
    if (currentChatId() !== chatId) { log('Chat changed during request, discarding.'); return false; }

    const memories = parseMemories(raw);
    if (memories === null) {
        console.warn(LOG, 'Could not parse model reply:', raw);
        toastr.error('The memory model did not reply with valid JSON. These messages will be tried again next time. (Turn on debug logging to see the reply.)', TITLE, { timeOut: 8000 });
        return false;
    }

    batch.activeThreads = parseActiveThreads(raw);
    const touched = new Set();
    let added = 0;
    // In-story date for the new memories: the one these messages had before they were re-read,
    // otherwise (if turned on) the latest date earlier in the story.
    const carried = (store.carryDates || []).filter(x => x.start <= end && x.end >= start);
    // A re-read message keeps its old date; otherwise the model's date (if on), then the carried-forward one.
    const carriedDate = carried[0]?.date || '';
    const forwardDate = !carriedDate && getSettings().dateCarryForward ? latestDateBefore(data, start) : '';
    const modelDates = !carriedDate && getSettings().modelDates;
    store.carryDates = (store.carryDates || []).filter(x => !carried.includes(x));
    await Lore.mutateBook(bookName, async (bookData) => {
        const existing = new Set(ourEntries(bookData).map(e => `${e.memClusters.charKey}|${norm(e.memClusters.memory)}`));
        for (const [seq, m] of memories.entries()) {
            // The character, and everyone the model says shares this memory: one linked copy each.
            const owners = [];
            for (const name of [m.character, ...m.sharedWith]) {
                const c = resolveCharacter(name, cast);
                if (!c || owners.some(o => o.key === c.key)) continue;
                const sig = `${c.key}|${norm(m.memory)}`;
                if (existing.has(sig)) continue;
                existing.add(sig);
                owners.push(c);
            }
            if (!owners.length) continue;
            const share = owners.length > 1 ? newId() : null;
            const fromModel = modelDates ? m.date : '';
            const dated = { ...m, date: carriedDate || fromModel || forwardDate, dateGuess: !!fromModel };
            for (const c of owners) {
                await Lore.addEntry(bookData, entryFields(c, dated, batch.id, { seq, pos: start + Math.min(0.99, (seq + 1) / 200), ...(share ? { share } : {}) }));
                touched.add(c.key);
                added++;
            }
        }
    });

    insertBatch(store, batch);
    await saveStore();
    log(`Batch ${start}-${end}: ${added} memories for ${touched.size} characters`);
    if (added) notify('success', `${added} new ${added === 1 ? 'memory' : 'memories'} for ${[...touched].map(k => cast.get(k)?.name || k).join(', ')}.`, { timeOut: 3000 });

    // A side character who is new in this batch and looks like someone already here.
    const fresh = [...touched].filter(k => k.startsWith('npc:') && !castBefore.has(k));
    if (fresh.length) {
        for (const p of likelySamePairs(await Lore.loadBook(bookName)).filter(x => fresh.includes(x.a.key) || fresh.includes(x.b.key))) {
            notify('info', `"${p.a.name}" and "${p.b.name}" may be the same person. You can combine them under Characters.`, { timeOut: 8000 });
        }
    }

    if (catchUp) {
        for (const key of touched) catchUp.touched.add(key);
        return true;
    }
    for (const key of touched) {
        await maybeConsolidate(bookName, key).catch(e => console.warn(LOG, 'Consolidation failed:', e));
    }
    for (const key of touched) {
        await maybeUpdateDigest(bookName, key).catch(e => console.warn(LOG, 'Overview update failed:', e));
    }
    await indexCharacters(bookName, [...touched]);
    return true;
}

/**
 * End of a catch-up: what each batch would have done, done once for every character
 * that got memories. If the run stopped early, only the vectors are made, so recall
 * finds the new memories; merging and overviews happen after the next batch.
 */
async function finishCatchUp(job, bookName, complete) {
    if (!job?.touched.size || !bookName || !Lore.bookExists(bookName)) return;
    const keys = [...job.touched];
    if (complete) {
        for (const key of keys) {
            for (let i = 0; i < TUNING.catchUpMergeRounds; i++) {
                const merged = await maybeConsolidate(bookName, key).catch(e => { console.warn(LOG, 'Consolidation failed:', e); return false; });
                if (!merged) break;
            }
        }
        for (const key of keys) await maybeUpdateDigest(bookName, key).catch(e => console.warn(LOG, 'Overview update failed:', e));
    }
    setStatus('Vectorizing new memories…');
    await indexCharacters(bookName, keys);
}

/** The in-story date of the latest dated memory before this message index. */
function latestDateBefore(data, index) {
    const starts = batchStarts();
    let best = null;
    for (const e of ourEntries(data)) {
        if (!e.memClusters.date) continue;
        const k = storyKey(e, starts);
        if (k < index && (!best || k > best.k)) best = { k, date: e.memClusters.date };
    }
    return best?.date || '';
}

function insertBatch(store, batch) {
    if (store.cutTail && batch.start <= store.cutTail.end && batch.end >= store.cutTail.start) delete store.cutTail;
    store.batches.push(batch);
    store.batches.sort((a, b) => a.start - b.start);
    invalidateOrder();
}

// ─── Consolidation ───────────────────────────────────────────────────

/**
 * When a character has too many memories, merge the oldest ones. The merged
 * entry remembers its sources, so if the chat is rolled back past one of
 * them, the surviving originals come back.
 */
async function maybeConsolidate(bookName, charKey) {
    const s = getSettings();
    if (!s.consolidate) return;
    const data = await Lore.loadBook(bookName);
    const mine = ourEntries(data).filter(e => e.memClusters.charKey === charKey).sort(byStoryOrder);
    if (mine.length <= Number(s.consolidateThreshold)) return;

    const groups = mergeGroups(data, mine, s);
    const pool = groups.flat();
    if (pool.length < 4) return;
    const meta0 = pool[0].memClusters;
    const targets = groups.map(g => Math.max(1, Math.ceil(g.length / 3)));
    const target = targets.reduce((a, b) => a + b, 0);
    const line = (e, n) => `${n}. ${e.memClusters.memory} (${e.memClusters.date ? `when: ${e.memClusters.date}; ` : ''}storyline: ${e.memClusters.thread || 'none'}; importance: ${e.memClusters.importance || 5})`;
    let n = 0;
    const prompt = fill(s.consolidatePrompt || DEFAULT_CONSOLIDATE_PROMPT, {
        character: meta0.character,
        char: meta0.character,
        target,
        memories: groups.length === 1 && !/"from"/.test(s.consolidatePrompt || DEFAULT_CONSOLIDATE_PROMPT)
            ? pool.map(e => line(e, ++n)).join('\n')
            : groups.map((g, gi) => `Group ${gi + 1} (merge into at most ${targets[gi]}):\n${g.map(e => line(e, ++n)).join('\n')}`).join('\n\n'),
    });
    setStatus(`Consolidating ${meta0.character}'s memories…`);
    const raw = await callLLM(s.systemPrompt || DEFAULT_SYSTEM_PROMPT, prompt);
    const reply = raw ? parseMemories(raw) : null;
    if (!reply?.length) { log('Consolidation skipped: no usable reply'); return; }

    // Which originals each merged memory combines, so each gets its own date and place.
    const groupOf = new Map();
    groups.forEach((g, gi) => g.forEach(e => groupOf.set(pool.indexOf(e) + 1, gi)));
    const withFrom = reply.some(m => m.from.length);
    const plan = [];   // { m, originals }
    if (withFrom) {
        const used = new Array(groups.length).fill(0);
        for (const m of reply) {
            const nums = [...new Set(m.from.map(Number).filter(x => groupOf.has(x)))];
            if (!nums.length) continue;
            const gi = groupOf.get(nums[0]);
            if (nums.some(x => groupOf.get(x) !== gi)) { log('Consolidation: a merged memory mixed groups; left out'); continue; }
            if (used[gi] >= targets[gi]) continue;
            used[gi]++;
            plan.push({ m, originals: nums.sort((a, b) => a - b).map(x => pool[x - 1]) });
        }
    } else if (groups.length === 1) {
        // A prompt without "from": the group is merged as one block, as before.
        for (const m of reply.slice(0, target)) plan.push({ m, originals: pool });
    } else {
        log('Consolidation skipped: the reply does not say which memories each merged one combines');
        return;
    }
    if (!plan.length) { log('Consolidation skipped: no usable merged memories'); return; }

    // Flattened originals, so a rollback can restore exactly what survives.
    // Deduplicated: every merged entry carries the whole list, so pooling several
    // merged entries again would otherwise multiply it with each merge.
    const flat = (list) => dedupeSources(list.flatMap(e => e.memClusters.sources?.length
        ? e.memClusters.sources
        : [{ sid: e.memClusters.id, batchId: e.memClusters.batchId, memory: e.memClusters.memory, keys: e.memClusters.keys, how: e.memClusters.how, source: e.memClusters.source, created: e.memClusters.created, importance: e.memClusters.importance, thread: e.memClusters.thread, entities: e.memClusters.entities, seq: e.memClusters.seq, anchor: e.memClusters.anchor, frac: e.memClusters.frac, pos: storyKey(e), date: e.memClusters.date }]));
    const c = { key: charKey, name: meta0.character, kind: meta0.kind, filter: pool[0].characterFilter?.names?.[0] || charKey.replace(/^card:/, '') };
    const gone = new Set(plan.flatMap(p => p.originals));

    await Lore.mutateBook(bookName, async (bookData) => {
        for (const e of gone) {
            if (Lore.isOurs(bookData.entries[e.uid], e.memClusters.id)) delete bookData.entries[e.uid];
        }
        for (const { m, originals } of plan) {
            const sources = flat(originals);
            const newest = sources.reduce((a, b) => (b.created > a.created ? b : a), sources[0]);
            const maxImportance = Math.max(...originals.map(e => e.memClusters.importance || 5));
            const threadCounts = new Map();
            for (const e of originals) if (e.memClusters.thread) threadCounts.set(e.memClusters.thread, (threadCounts.get(e.memClusters.thread) || 0) + 1);
            const commonThread = [...threadCounts].sort((a, b) => b[1] - a[1])[0]?.[0] || '';
            const entities = [];
            const seenEnt = new Set();
            for (const e of originals) for (const ent of e.memClusters.entities || []) {
                if (!seenEnt.has(norm(ent.name))) { seenEnt.add(norm(ent.name)); entities.push(ent); }
            }
            await Lore.addEntry(bookData, entryFields(c, {
                ...m,
                how: 'experienced',
                importance: m.importance ?? maxImportance,
                thread: m.thread || commonThread,
                entities,
                date: dateSpan(originals.map(e => e.memClusters.date)),
            }, newest.batchId, { sources, consolidated: true }));
        }
    });
    notify('info', `Merged ${gone.size} of ${meta0.character}'s oldest memories into ${plan.length}.`);
    return true;
}

/** Start and end of a date or a date range ("Day 1 – Day 3"). */
function dateEnds(d) {
    const parts = String(d || '').split(' – ');
    return [parts[0].trim().toLowerCase(), parts[parts.length - 1].trim().toLowerCase()];
}

/** True when two dates written the same way skip a step: "Day 2" → "Day 9". */
function numbersSkip(a, b) {
    // The leading count on its own: "Day 1, morning" → "Day 3, evening" skips Day 2.
    const la = a.match(/^(\D*?)(\d+)/), lb = b.match(/^(\D*?)(\d+)/);
    if (la && lb && la[1] === lb[1] && Math.abs(Number(la[2]) - Number(lb[2])) > 1) return true;
    if (a.replace(/\d+/g, '#') !== b.replace(/\d+/g, '#')) return false;
    const x = (a.match(/\d+/g) || []).map(Number);
    const y = (b.match(/\d+/g) || []).map(Number);
    const diff = x.map((v, i) => Math.abs(v - y[i])).filter(d => d > 0);
    return diff.length > 1 || diff.some(d => d > 1);
}

/**
 * The runs of a character's oldest memories that may be merged together, in story
 * order. Memories you edited split runs. With mergeDates 'same', only memories with
 * the same date (or both undated) share a run; with 'gap', different dates may share
 * one only when the story goes straight from one to the next.
 */
function mergeGroups(data, mine, s = getSettings()) {
    const mode = s.mergeDates === 'same' ? 'same' : 'gap';
    const limit = Math.max(4, Number(s.consolidateCount) || 20);
    const starts = batchStarts();
    // Every dated memory in the chat, in story order, to see dates the character missed.
    const timeline = ourEntries(data).filter(e => e.memClusters.date).map(e => ({ k: storyKey(e, starts), d: dateEnds(e.memClusters.date) }));
    const split = (a, b) => {
        const da = a.memClusters.date || '', db = b.memClusters.date || '';
        if (da.trim().toLowerCase() === db.trim().toLowerCase()) return false;
        if (mode === 'same' || !da || !db) return true;
        const [, endA] = dateEnds(da);
        const [startB] = dateEnds(db);
        if (endA === startB) return false;
        if (numbersSkip(endA, startB)) return true;
        const ka = storyKey(a, starts), kb = storyKey(b, starts);
        return timeline.some(t => t.k > ka && t.k < kb && t.d[0] !== endA && t.d[1] !== startB);
    };
    const groups = [];
    let run = [];
    let count = 0;
    const close = () => { if (run.length >= 2) { groups.push(run); count += run.length; } run = []; };
    for (const e of mine) {
        if (count >= limit) break;
        const mergeable = !e.memClusters.edited && !e.memClusters.pinned && entryMemory(e) === e.memClusters.memory;
        if (!mergeable) { close(); continue; }
        if (run.length && split(run[run.length - 1], e)) close();
        run.push(e);
        if (count + run.length >= limit) close();
    }
    close();
    return groups;
}

// ─── Overview per character ──────────────────────────────────────────

/**
 * Keep a short overview of everything a character knows, rewritten after
 * enough new memories. Recall always sends it, so the character keeps the big
 * picture even when the search misses something.
 */
/**
 * What an overview was written from: the words, dates and importance of the
 * character's memories, in any order. Same basis, same overview.
 */
function digestBasis(mine) {
    return Vec.hashText(mine.map(e => `${clampImportance(e.memClusters.importance)}|${norm(datedMemory(e))}`).sort().join('\n'));
}

/** This chat's store, if it belongs to that lorebook (overviews are kept there between opens). */
function storeFor(bookName) {
    const store = getStore();
    return store && store.bookName === bookName ? store : null;
}

async function writeDigest(bookName, c, text, updatedAt, basis) {
    const s = getSettings();
    await Lore.mutateBook(bookName, async (bookData) => {
        for (const e of digestEntries(bookData)) if (e.memClusters.charKey === c.key) delete bookData.entries[e.uid];
        const fields = {
            comment: `🧠 ${c.name}: overview`,
            content: renderDigest(c.name, text),
            key: namesOf(c),
            keysecondary: [],
            constant: true,
            disable: s.activation !== ACTIVATION.KEYWORD,
            position: Number(s.wiPosition),
            depth: Number(s.wiDepth),
            role: Number(s.wiRole),
            order: Number(s.wiOrder) - 1,
            excludeRecursion: true,
            preventRecursion: true,
            addMemo: true,
            memClusters: { id: newId(), digest: true, charKey: c.key, character: c.name, kind: c.kind, text, updatedAt, basis, created: Date.now() },
        };
        if (c.kind === KIND.CARD && c.filter) fields.characterFilter = { isExclude: false, names: [c.filter], tags: [] };
        await Lore.addEntry(bookData, fields);
    });
}

async function maybeUpdateDigest(bookName, charKey, { force = false } = {}) {
    const s = getSettings();
    if (!s.digestEnabled) return false;
    const data = await Lore.loadBook(bookName);
    const mine = ourEntries(data).filter(e => e.memClusters.charKey === charKey).sort(byStoryOrder);
    if (!mine.length || (!force && mine.length < Number(s.digestMinMemories))) return false;
    const old = digestFor(data, charKey);
    const basis = digestBasis(mine);
    const own = storeFor(bookName);
    const c = { key: charKey, name: mine[0].memClusters.character, kind: mine[0].memClusters.kind, filter: mine[0].characterFilter?.names?.[0] };
    // No overview in the lorebook, but one was written before from exactly these memories
    // (it was taken out by an undo, an edit put back, or a re-read with the same result): use it again.
    const kept = own?.digestKept?.[charKey];
    if (!old && !force && kept?.text && kept.basis === basis) {
        await writeDigest(bookName, c, kept.text, kept.updatedAt || 0, basis);
        log(`Overview for ${c.name} put back: its memories are unchanged.`);
        return true;
    }
    // The last try for these exact memories failed: wait until they change (a new memory, an edit,
    // a merge), or until TUNING.digestRetryHours have passed, instead of asking on every open.
    const failed = own?.digestFailed?.[charKey];
    if (!force && failed?.basis === basis && Date.now() - (failed.at || 0) < TUNING.digestRetryHours * 3600_000) return false;
    if (old?.memClusters.basis === basis && !force) return false;
    const since = old?.memClusters.updatedAt || 0;
    const newer = mine.filter(e => timeKey(e) > since);
    if (old && !force && newer.length < Math.max(1, Number(s.digestEvery) || 1)) return false;

    let pick = old && !force ? newer : mine;
    if (pick.length > TUNING.digestSourceMax) {
        const keep = new Set([...pick].sort((a, b) => (b.memClusters.importance || 5) - (a.memClusters.importance || 5)).slice(0, TUNING.digestSourceMax).map(e => e.uid));
        pick = pick.filter(e => keep.has(e.uid));
    }
    const meta0 = mine[0].memClusters;
    const prompt = fill(s.digestPrompt || DEFAULT_DIGEST_PROMPT, {
        character: meta0.character,
        char: meta0.character,
        previous: old && !force ? digestText(old) : '(none yet)',
        memories: pick.map(e => `- [${e.memClusters.importance || 5}] ${datedMemory(e)}`).join('\n'),
        words: Number(s.digestWords) || 200,
    });
    setStatus(`Writing ${meta0.character}'s overview…`);
    const raw = await callLLM(s.systemPrompt || DEFAULT_SYSTEM_PROMPT, prompt);
    const text = Smart.limitWords(cleanReply(raw).replace(/^```\w*|```$/g, '').trim().replace(/\s+/g, ' '), Math.round((Number(s.digestWords) || 200) * 1.5));
    const still = storeFor(bookName);
    if (!text) {
        // Remember the failure, so opening the chat again doesn't ask again for the same memories.
        if (still) { still.digestFailed = { ...(still.digestFailed || {}), [charKey]: { basis, at: Date.now() } }; await saveStore(); }
        log(`Overview for ${c.name} not written; tried again once ${c.name}'s memories change.`);
        return false;
    }

    const updatedAt = mine.reduce((mx, e) => Math.max(mx, timeKey(e)), 0);
    await writeDigest(bookName, c, text, updatedAt, basis);
    if (still) {
        if (still.digestFailed) delete still.digestFailed[charKey];
        still.digestKept = { ...(still.digestKept || {}), [charKey]: { text, basis, updatedAt } };
        await saveStore();
    }
    log(`Overview written for ${c.name}`);
    return true;
}

/** Write overviews for characters that should have one but don't (after a rollback or deletion). */
async function refreshMissingDigests(bookName) {
    const s = getSettings();
    if (!s.digestEnabled || !bookName || !Lore.bookExists(bookName)) return;
    const data = await Lore.loadBook(bookName);
    const counts = new Map();
    for (const e of ourEntries(data)) counts.set(e.memClusters.charKey, (counts.get(e.memClusters.charKey) || 0) + 1);
    for (const [key, n] of counts) {
        if (n >= Number(s.digestMinMemories) && !digestFor(data, key)) {
            await maybeUpdateDigest(bookName, key).catch(e => console.warn(LOG, 'Overview update failed:', e));
        }
    }
}

// ─── Merged-source repair ────────────────────────────────────────────

function sourceKey(src) {
    return src?.sid || `${src?.batchId || ''}|${norm(src?.memory || '')}`;
}

/** One copy of each original memory, in the order first seen. */
function dedupeSources(list) {
    const seen = new Map();
    for (const src of list || []) {
        if (!src || typeof src !== 'object') continue;
        const k = sourceKey(src);
        if (!seen.has(k)) seen.set(k, src);
    }
    return [...seen.values()];
}

const repairedBooks = new Set();

/**
 * Versions up to 1.2.0 copied merged sources over and over, so after several
 * merges a lorebook could grow past what JavaScript can save ("Invalid string
 * length"). Shrink such books once per session.
 */
async function repairBook(bookName) {
    if (!bookName || repairedBooks.has(bookName) || !Lore.bookExists(bookName)) return;
    const data = await Lore.loadBook(bookName);
    if (!data) return;
    const needs = Object.values(data.entries || {}).some(e => {
        const src = e?.memClusters?.sources;
        return Array.isArray(src) && src.length > 1 && dedupeSources(src).length !== src.length;
    });
    if (!needs) { repairedBooks.add(bookName); return; }
    let before = 0;
    let after = 0;
    await Lore.mutateBook(bookName, (d) => {
        for (const e of Object.values(d.entries || {})) {
            const m = e?.memClusters;
            if (!Array.isArray(m?.sources)) continue;
            before += m.sources.length;
            m.sources = dedupeSources(m.sources);
            after += m.sources.length;
        }
    });
    repairedBooks.add(bookName);
    log(`Repaired ${bookName}: merged sources ${before} -> ${after}`);
    notify('info', `Repaired this chat's memory lorebook: removed ${(before - after).toLocaleString()} duplicate copies of merged memories that had made it too large to save.`, { timeOut: 8000 });
}

// ─── Verification & rollback ─────────────────────────────────────────

/** Find a hash sequence in the chat, trying the old start first. */
function locate(cur, hashes, hint, from) {
    const fits = (p) => p >= from && p + hashes.length <= cur.length && hashes.every((h, i) => cur[p + i] === h);
    if (fits(hint)) return hint;
    for (let p = from; p + hashes.length <= cur.length; p++) {
        if (cur[p] === hashes[0] && fits(p)) return p;
    }
    return -1;
}

/**
 * Re-align read batches with the chat. Batches whose messages were edited,
 * swiped or deleted are undone (their memories removed) and become gaps that
 * the next update reads again. Returns the number of batches undone.
 */
async function verifyHistory() {
    // A branch that ends inside a read batch: that batch is undone with the rest, and the
    // part still in the branch is read again right away, so its memories stay.
    const before = getStore();
    const chatLen = SillyTavern.getContext().chat.length;
    const cutBatch = before?.trimAfterEnd ? before.batches.find(b => b.start < chatLen && b.end >= chatLen) : null;
    const undone = await verifyBatches();
    const store = getStore();
    if (store?.cutTail && store.cutTail.end >= chatLen) delete store.cutTail;
    if (store?.trimAfterEnd) {
        const len = chatLen;
        if (cutBatch) store.cutTail = { start: cutBatch.start, end: len - 1 };
        const removed = store.bookName && Lore.bookExists(store.bookName) && !store.sharedFork ? await trimAfterEnd(store.bookName, len) : 0;
        delete store.trimAfterEnd;
        if (store.skipBefore > len) store.skipBefore = len;
        // Dates kept from undone batches past the branch's end belong to the chat it came
        // from: new messages read at those places must not get them.
        if (store.carryDates?.length) store.carryDates = store.carryDates.filter(x => x.start < len);
        await saveStore();
        if (removed) {
            log(`Branch: removed ${removed} memories from after message ${len - 1}`);
            notify('info', `This branch ends earlier than the chat it came from: removed ${removed} ${removed === 1 ? 'memory' : 'memories'} from after that point.`, { timeOut: 4000 });
        }
    }
    return undone;
}

/**
 * After a branch from an earlier message: remove every memory placed after the
 * branch's last message, including ones you edited, pinned or added by hand,
 * since none of that has happened in this branch. Overviews of those characters
 * are rewritten later, unless you wrote them yourself.
 */
async function trimAfterEnd(bookName, len) {
    const starts = batchStarts();
    const keys = new Set();
    let removed = 0;
    await Lore.mutateBook(bookName, (d) => {
        for (const e of ourEntries(d)) {
            if (entryPlace(e, starts).key < len) continue;
            keys.add(e.memClusters.charKey);
            delete d.entries[e.uid];
            removed++;
        }
        for (const e of digestEntries(d)) if (!e.memClusters.edited && keys.has(e.memClusters.charKey)) delete d.entries[e.uid];
    });
    invalidateOrder();
    return removed;
}

/** Undo read batches whose messages changed. Returns how many were undone. */
async function verifyBatches() {
    const store = getStore();
    if (!store || !store.batches.length) return 0;
    if (!store.sharedFork) await repairBook(store.bookName);
    const chat = SillyTavern.getContext().chat;
    const cur = chat.map(msgHash);
    const stale = [];
    let cursor = 0;
    let moved = false;
    for (const b of [...store.batches].sort((x, y) => x.start - y.start)) {
        const pos = locate(cur, b.hashes || [], b.start, cursor);
        if (pos === -1 || !b.hashes?.length) { stale.push(b); continue; }
        if (pos !== b.start) { b.start = pos; b.end = pos + b.hashes.length - 1; moved = true; }
        cursor = b.end + 1;
    }
    invalidateOrder();
    if (store.skipBefore > chat.length) { store.skipBefore = chat.length; moved = true; }
    if (!stale.length) { if (moved) await saveStore(); return 0; }

    const staleIds = new Set(stale.map(b => b.id));
    // Remove the memories first: if that fails, the batches stay recorded and
    // the rollback is tried again, instead of the messages being read twice.
    if (store.bookName && Lore.bookExists(store.bookName) && !store.sharedFork) {
        const lostDates = await removeBatchEntries(store.bookName, staleIds);
        // Remember the dates of what was undone: memories read again from those messages get them back.
        for (const b of stale) {
            const date = lostDates?.get(b.id);
            if (date) (store.carryDates = store.carryDates || []).push({ start: b.start, end: b.end, date });
        }
    }
    store.batches = store.batches.filter(b => !staleIds.has(b.id));
    store.sharedFork = false;
    await saveStore();
    log(`Undid ${stale.length} batch(es) whose messages changed`);
    notify('info', `Messages changed: undid ${stale.length} memory ${stale.length === 1 ? 'batch' : 'batches'}; ${stale.length === 1 ? 'it' : 'they'} will be read again.`, { timeOut: 3000 });
    return stale.length;
}

async function removeBatchEntries(bookName, batchIds) {
    let restored = 0;
    const lostDates = new Map();   // batchId -> Map(date -> count), so re-read memories get their date back
    await Lore.mutateBook(bookName, async (data) => {
        // 1. Remove entries from undone batches. A merged entry goes if any of its
        //    sources was undone; its surviving sources come back unmerged.
        const toRestore = new Map();   // sid -> { c, src }
        const removedKeys = new Set();
        const starts = batchStarts();   // undone batches are still listed here, at their old place
        for (const e of ourEntries(data)) {
            const m = e.memClusters;
            const hit = batchIds.has(m.batchId) || (m.sources || []).some(src => batchIds.has(src.batchId));
            // Memories you edited by hand or set to always recall are yours: rollbacks leave them alone.
            if (!hit || m.edited || m.pinned) {
                // Kept, but anchored to an undone batch: pin it where it was.
                const p = entryPlace(e, starts);
                if (p.anchor !== POS && batchIds.has(p.anchor)) setPlace(m, { anchor: POS, frac: p.key }, starts);
                continue;
            }
            // A merged entry's undone originals each carry their own date, not the merged range.
            const lost = m.sources?.length ? m.sources.filter(src => batchIds.has(src.batchId)) : [m];
            for (const x of lost) {
                if (!x.date || !batchIds.has(x.batchId)) continue;
                if (!lostDates.has(x.batchId)) lostDates.set(x.batchId, new Map());
                lostDates.get(x.batchId).set(x.date, (lostDates.get(x.batchId).get(x.date) || 0) + 1);
            }
            delete data.entries[e.uid];
            removedKeys.add(m.charKey);
            const c = { key: m.charKey, name: m.character, kind: m.kind, filter: e.characterFilter?.names?.[0] };
            for (const src of m.sources || []) {
                if (batchIds.has(src.batchId)) continue;
                const sid = src.sid || `${m.charKey}|${norm(src.memory)}`;
                if (!toRestore.has(sid)) toRestore.set(sid, { c, src });
            }
        }
        // Overviews of affected characters may mention undone facts: drop them; they are rewritten later.
        const affected = new Set([...toRestore.values()].map(x => x.c.key));
        for (const e of digestEntries(data)) if (!e.memClusters.edited && (affected.has(e.memClusters.charKey) || removedKeys.has(e.memClusters.charKey))) delete data.entries[e.uid];
        // 2. Restore each surviving original once, unless an identical memory is still there.
        const present = new Set(ourEntries(data).map(e => `${e.memClusters.charKey}|${norm(e.memClusters.memory)}`));
        const ordered = [...toRestore.values()].sort((a, b) => (a.src.created || 0) - (b.src.created || 0));
        for (const { c, src } of ordered) {
            const sig = `${c.key}|${norm(src.memory)}`;
            if (present.has(sig)) continue;
            present.add(sig);
            await Lore.addEntry(data, entryFields(c, src, src.batchId, { created: src.created, seq: src.seq, anchor: src.anchor, frac: src.frac, pos: src.pos }));
            restored++;
        }
    });
    if (restored) log(`Restored ${restored} original memories after rollback`);
    // A batch's date is given back only if its dated memories all had the same one. With
    // several dates, one date for all would be wrong for most: they are dated again instead.
    return new Map([...lostDates].filter(([, m]) => m.size === 1).map(([id, m]) => [id, [...m.keys()][0]]));
}

// ─── Planning ────────────────────────────────────────────────────────

/**
 * Work waiting in this chat: gaps between read batches (always repaired),
 * and the unread tail up to the hold-back point.
 * Returns { ranges: [{start,end,turns}], tailTurns, gapTurns }.
 * includeHeld: also read the held-back replies (manual "Update now").
 */
function planWork({ includeHeld = false, per: perOverride = 0 } = {}) {
    const s = getSettings();
    const store = getStore();
    const chat = SillyTavern.getContext().chat || [];
    if (!store) return { ranges: [], tailTurns: 0, gapTurns: 0 };

    const replies = [];
    chat.forEach((m, i) => { if (isReply(m)) replies.push(i); });
    const hold = includeHeld ? 0 : Math.max(0, Number(s.holdBackTurns) || 0);
    const eligibleEnd = hold ? (replies.length > hold ? replies[replies.length - hold - 1] : -1) : chat.length - 1;

    // Unread spans
    const spans = [];
    let cursor = Math.max(0, Number(store.skipBefore) || 0);
    for (const b of [...store.batches].sort((a, x) => a.start - x.start)) {
        if (b.end < cursor) continue;
        if (b.start > cursor) spans.push({ start: cursor, end: b.start - 1, gap: true });
        cursor = Math.max(cursor, b.end + 1);
    }
    // The kept part of a batch a branch cut in half is read now, even without a reply after it.
    const cut = store.cutTail;
    if (cut && cursor <= cut.end && cut.end < chat.length) {
        spans.push({ start: cursor, end: cut.end, gap: true });
        cursor = cut.end + 1;
    }
    if (cursor <= eligibleEnd) spans.push({ start: cursor, end: eligibleEnd, gap: false });

    // Split spans into batches of at most maxTurnsPerBatch replies
    const per = Math.max(1, Number(perOverride || s.maxTurnsPerBatch) || 1);
    const ranges = [];
    let tailTurns = 0, gapTurns = 0;
    for (const sp of spans) {
        let start = sp.start, count = 0;
        for (let i = sp.start; i <= sp.end; i++) {
            if (!isReply(chat[i])) continue;
            count++;
            if (count === per) {
                ranges.push({ start, end: i, turns: count, gap: sp.gap });
                start = i + 1;
                count = 0;
            }
        }
        if (start <= sp.end) {
            if (sp.gap) ranges.push({ start, end: sp.end, turns: count, gap: true });
            else if (count > 0) {
                // Tail: end at the last reply so a trailing user message waits for its answer.
                let last = sp.end;
                while (last >= start && !isReply(chat[last])) last--;
                ranges.push({ start, end: last, turns: count, gap: false });
            }
        }
        const turns = ranges.filter(r => r.start >= sp.start && r.end <= sp.end).reduce((a, r) => a + r.turns, 0);
        if (sp.gap) gapTurns += turns; else tailTurns += turns;
    }
    return { ranges, tailTurns, gapTurns };
}

// ─── Runner ──────────────────────────────────────────────────────────

let running = false;
/**
 * Set while catching up (a backlog or a rebuild): batches are bigger, and merging,
 * overviews and vectors wait until every batch is read. { touched: Set of charKeys }
 */
let catchUp = null;

/** Replies per request for a run that reads this many batches at the normal size. */
function catchUpSize(batches) {
    const s = getSettings();
    const normal = Math.max(1, Number(s.maxTurnsPerBatch) || 1);
    return batches >= TUNING.catchUpBatches ? Math.max(normal, Number(s.catchUpTurnsPerBatch) || normal) : normal;
}
let rerunWanted = false;
const backlogDeferred = new Set();

/**
 * Popup with a "replies per request" field and a live request count. Returns
 * { result, size }: the button pressed (Popup result) and the size entered.
 * The size is remembered as the catch-up size, so the next question starts there.
 */
async function askWithBatchSize(intro, turns, buttons) {
    const ctx = SillyTavern.getContext();
    const s = getSettings();
    let size = Math.max(1, Math.min(50, Number(s.catchUpTurnsPerBatch) || Number(s.maxTurnsPerBatch) || 4));
    const requests = (n) => Math.max(1, Math.ceil(turns / n));
    const html = `<h3>${TITLE}</h3>${intro}
        <label for="mc_bl_size"><b>Replies per request</b></label>
        <input id="mc_bl_size" class="text_pole" type="number" min="1" max="50" value="${size}" style="max-width: 8em;">
        <p><small>Bigger batches mean fewer requests, so it's faster. Smaller ones let the memory model catch more small details. This takes about <b id="mc_bl_requests">${requests(size)}</b> requests.</small></p>`;
    const shown = ctx.callGenericPopup(html, ctx.POPUP_TYPE.TEXT, '', buttons);
    const input = document.getElementById('mc_bl_size');
    input?.addEventListener('input', () => {
        const n = Math.round(Number(input.value));
        if (n >= 1 && n <= 50) {
            size = n;
            const out = document.getElementById('mc_bl_requests');
            if (out) out.textContent = String(requests(n));
        }
    });
    const result = await shown;
    if (s.catchUpTurnsPerBatch !== size) { s.catchUpTurnsPerBatch = size; ctx.saveSettingsDebounced(); $('#mc_settings [data-setting="catchUpTurnsPerBatch"]').val(size); }
    return { result, size };
}

/** Ask what to do with a backlog. Returns { choice: 'all' | 'skip' | 'later', size }. */
async function askBacklog(turns) {
    const ctx = SillyTavern.getContext();
    try {
        const { result, size } = await askWithBatchSize(
            `<p>This chat has <b>${turns}</b> replies that have not been read for memories yet. Do you want to read them now?</p>`,
            turns,
            {
                okButton: 'Read all now',
                cancelButton: 'Not now',
                customButtons: [{ text: 'Skip history, start from here', result: 2, appendAtEnd: true }],
            });
        if (result === ctx.POPUP_RESULT.AFFIRMATIVE || result === 1) return { choice: 'all', size };
        if (result === 2) return { choice: 'skip', size };
        return { choice: 'later', size };
    } catch {
        return { choice: window.confirm(`${TITLE}: read ${turns} unread replies for memories now?`) ? 'all' : 'later', size: 0 };
    }
}

/**
 * Process waiting work. force: ignore the turn threshold and backlog question.
 */
async function runUpdate({ force = false, per: chosenPer = 0 } = {}) {
    const s = getSettings();
    if (!s.enabled || !hasChat()) return;
    if (s.paused && !force) return;
    if (running) { rerunWanted = true; return; }
    running = true;
    updateButtons();
    const chatId = currentChatId();
    let offerAfter = false;
    try {
        await forkIfCopied();
        await verifyHistory();
        let plan = planWork({ includeHeld: force });
        const store = getStore();
        if (!plan.ranges.length) { await refreshMissingDigests(store?.bookName); return; }
        const hasGaps = plan.ranges.some(r => r.gap);
        if (!force && !hasGaps && plan.tailTurns < Math.max(1, Number(s.turnsPerUpdate) || 1)) return;

        // A backlog is asked about every time one builds up (unless put off this session).
        if (!force && plan.tailTurns > Number(s.backlogPromptTurns)) {
            if (backlogDeferred.has(chatId)) return;
            const { choice, size } = await askBacklog(plan.tailTurns);
            if (choice === 'later') { backlogDeferred.add(chatId); return; }
            if (size) chosenPer = size;
            if (choice === 'all') offerAfter = true;
            if (choice === 'skip') {
                const tail = plan.ranges.filter(r => !r.gap);
                store.skipBefore = (tail[tail.length - 1]?.end ?? -1) + 1;
            }
            store.backlog = 'done';
            await saveStore();
            plan = planWork({ includeHeld: force });
        }

        let done = 0, failed = false;
        // Catching up: bigger batches, and merging, overviews and vectors once at the end.
        // A size picked in the backlog or rebuild question is used as it is.
        if (chosenPer || plan.ranges.length >= TUNING.catchUpBatches) {
            const per = chosenPer || catchUpSize(plan.ranges.length);
            if (per !== (Number(s.maxTurnsPerBatch) || 1)) plan = planWork({ includeHeld: force, per });
            catchUp = { touched: new Set() };
            log(`Catching up: ${plan.ranges.length} batches of up to ${per} replies`);
        }
        for (const r of plan.ranges) {
            if (currentChatId() !== chatId || !getSettings().enabled) break;
            if (getSettings().paused && !force) break;
            const ok = await processRange(r.start, r.end);
            if (!ok) { failed = true; break; }
            done++;
        }
        if (done > 1) notify('info', `Read ${done} batches for memories.`);
        const job = catchUp;
        catchUp = null;
        if (job && currentChatId() === chatId) await finishCatchUp(job, getStore()?.bookName, !failed && done === plan.ranges.length);
        if (!failed && currentChatId() === chatId) await refreshMissingDigests(getStore()?.bookName);
        if (failed) log('Stopped after a failed batch; will retry on the next update.');
    } catch (e) {
        // Stopped while catching up: still vectorize what was read, so recall finds it.
        const job = catchUp;
        catchUp = null;
        if (job && currentChatId() === chatId) await finishCatchUp(job, getStore()?.bookName, false).catch(err => console.warn(LOG, 'Vectorizing after stop failed:', err));
        if (e?.message === ABORTED) notify('warning', 'Memory update stopped.');
        else { console.error(LOG, e); toastr.error(`Memory update error: ${e?.message || e}`, TITLE); }
    } finally {
        running = false;
        catchUp = null;
        setStatus('');
        updateButtons();
        updateUI();
        if (rerunWanted) { rerunWanted = false; scheduleUpdate(); }
        if (offerAfter && currentChatId() === chatId) setTimeout(() => offerRegroup(), 300);
    }
}

function isGenerationBusy() {
    const ctx = SillyTavern.getContext();
    if (ctx.streamingProcessor && !ctx.streamingProcessor.isFinished) return true;
    const stop = document.getElementById('mes_stop');
    return !!stop && getComputedStyle(stop).display !== 'none';
}

let updateTimer = null;

/** Run an update once the delay has passed and ST has been idle a moment. */
function scheduleUpdate() {
    clearTimeout(updateTimer);
    const delay = Math.max(TUNING.messageReceivedDelay, (Number(getSettings().updateDelaySeconds) || 0) * 1000);
    let idleSince = null;
    const tick = async () => {
        updateTimer = null;
        if (!getSettings().enabled) return;
        if (isGenerationBusy()) { idleSince = null; updateTimer = setTimeout(tick, TUNING.generationIdlePoll); return; }
        idleSince = idleSince ?? Date.now();
        const left = TUNING.generationIdleSettle - (Date.now() - idleSince);
        if (left > 0) { updateTimer = setTimeout(tick, left); return; }
        await runUpdate();
    };
    updateTimer = setTimeout(tick, delay);
}

function stopUpdate() {
    clearTimeout(updateTimer);
    abortController?.abort();
}

// ─── Vector index & recall ───────────────────────────────────────────

/** Embed (or sync) the memories of these characters so recall is fast. */
async function indexCharacters(bookName, charKeys) {
    const s = getSettings();
    if (s.activation !== ACTIVATION.VECTOR || !charKeys.length) return;
    try {
        const data = await Lore.loadBook(bookName);
        const entries = ourEntries(data);
        for (const key of charKeys) {
            const items = entries.filter(e => e.memClusters.charKey === key).map(e => ({ id: e.uid, text: entryMemory(e) }));
            await Vec.indexItems(s, collectionKey(key), items);
        }
    } catch (e) {
        console.warn(LOG, 'Vector indexing failed:', e);
        notify('warning', `Could not vectorize memories: ${e.message}`);
    }
}

async function reindexAll() {
    const store = getStore();
    if (!store?.bookName || !Lore.bookExists(store.bookName)) { toastr.info('No memories in this chat yet.', TITLE); return; }
    const data = await Lore.loadBook(store.bookName);
    const keys = [...new Set(ourEntries(data).map(e => e.memClusters.charKey))];
    setStatus('Vectorizing…');
    const prev = getSettings().activation;
    getSettings().activation = ACTIVATION.VECTOR;
    try { await indexCharacters(store.bookName, keys); } finally { getSettings().activation = prev; setStatus(''); }
    toastr.success(`Vectorized memories for ${keys.length} character(s).`, TITLE);
}

function recentQueryText(chat) {
    const n = Math.max(1, Number(getSettings().vecQueryMessages) || 1);
    const picked = [];
    for (let i = chat.length - 1; i >= 0 && picked.length < n; i--) {
        const m = chat[i];
        if (isStory(m) && m.mes?.trim()) picked.unshift(`${m.name}: ${m.mes.trim()}`);
    }
    return picked.join('\n').slice(-6000);
}

function withTimeout(p, ms) {
    return Promise.race([p, new Promise((_, rej) => setTimeout(() => rej(new Error('recall timed out')), ms))]);
}

/** Storylines active in the most recent batches. */
function activeThreadSet() {
    const store = getStore();
    const n = Math.max(1, Number(getSettings().threadWindow) || 1);
    const recent = [...(store?.batches || [])].sort((a, b) => b.end - a.end).slice(0, n);
    return new Set(recent.flatMap(b => b.activeThreads || []).map(t => Smart.normText(t).trim()));
}

/**
 * Pick a character's memories for this moment: the newest few, the most
 * important ones, and the best matches (smart or vector), in story order.
 */
async function recallFor(c, entries, query, topK, recentN) {
    const s = getSettings();
    const mine = entries.filter(e => e.memClusters.charKey === c.key).sort(byStoryOrder);
    if (!mine.length) return [];
    const ids = new Set(recentN > 0 ? mine.slice(-recentN).map(e => e.uid) : []);
    // Memories you set to always recall are in every time, on top of the best matches.
    for (const e of mine) if (e.memClusters.pinned) ids.add(e.uid);
    const always = Number(s.alwaysImportance) || 0;
    if (always > 0) {
        for (const e of mine.filter(x => (x.memClusters.importance || 0) >= always).slice(-Math.max(0, Number(s.alwaysMax) || 0))) ids.add(e.uid);
    }

    let picked = 0;
    const take = (id) => { if (picked >= topK) return; if (!ids.has(id)) { ids.add(id); picked++; } };

    if (s.activation === ACTIVATION.SMART) {
        const ranked = Smart.rankSmart({
            docs: mine.map(e => ({
                id: e.uid,
                text: `${entryMemory(e)} ${(e.memClusters.keys || []).join(' ')}`,
                entities: (e.memClusters.entities || []).map(x => [x.name, ...(x.aliases || [])]),
                importance: e.memClusters.importance,
                thread: e.memClusters.thread,
                order: storyKey(e),
            })),
            query,
            activeThreads: activeThreadSet(),
            weights: {
                relevance: s.smartWeightRelevance,
                entities: s.smartWeightEntities,
                thread: s.smartWeightThread,
                importance: s.smartWeightImportance,
                recency: s.smartWeightRecency,
            },
            halfLife: s.smartHalfLife,
            ownerNames: [c.name],
        });
        log(`Smart recall for ${c.name}:`, ranked.slice(0, topK).map(r => `${r.id}:${r.score.toFixed(2)}`).join(' '));
        for (const r of ranked) take(r.id);
    } else {
        try {
            const ranked = await withTimeout(Vec.rankItems(s, collectionKey(c.key), mine.map(e => ({ id: e.uid, text: entryMemory(e) })), query, topK + ids.size, Number(s.vecThreshold) || 0), TUNING.recallTimeout);
            for (const r of ranked) take(r.id);
        } catch (e) {
            console.warn(LOG, `Recall for ${c.name} fell back to recent memories:`, e?.message || e);
        }
    }
    return mine.filter(e => ids.has(e.uid));
}

function injectionPlacement() {
    const s = getSettings();
    const position = INJECTION_POSITIONS[s.injectPosition] ?? INJECTION_POSITIONS.in_chat;
    const depth = s.injectPosition === 'chat_top' ? TUNING.topDepth : Math.max(0, Number(s.injectDepth) || 0);
    const role = INJECTION_ROLES[s.injectRole] ?? INJECTION_ROLES.system;
    return { position, depth, role };
}

const REMINDER_KEY = `${MODULE}_reminder`;

function clearInjection() {
    try {
        const { setExtensionPrompt } = SillyTavern.getContext();
        const p = injectionPlacement();
        setExtensionPrompt(MODULE, '', p.position, p.depth, false, p.role);
        setExtensionPrompt(REMINDER_KEY, '', INJECTION_POSITIONS.in_chat, 0, false, INJECTION_ROLES.system);
    } catch { /* ignore */ }
}

function joinNames(names) {
    return names.length < 2 ? (names[0] || '') : `${names.slice(0, -1).join(', ')} and ${names[names.length - 1]}`;
}

/** Build the memory block for the character about to speak. */
async function buildRecallBlock(chat, speaker = currentSpeakerCard()) {
    const r = await buildRecall(chat, speaker);
    return r.reminder ? `${r.block}\n\n${r.reminder}` : r.block;
}

/**
 * What is sent before a reply: every character's memories inside one wrapper with the
 * rules for using them, and a short reminder for the very end of the chat.
 */
async function buildRecall(chat, speaker = currentSpeakerCard()) {
    const s = getSettings();
    const store = getStore();
    const none = { block: '', reminder: '' };
    if (!store?.bookName || !speaker || !Lore.bookExists(store.bookName)) return none;
    const data = await Lore.loadBook(store.bookName);
    const entries = ourEntries(data);
    // Before anything has been read, telling the model a character knows nothing would be wrong.
    if (!entries.length && !store.batches?.length) return none;
    const query = recentQueryText(chat);
    const topK = Number(s.vecTopK) || 8;

    const blocks = [];
    const names = [];
    const add = (c, list, always = false) => {
        const dg = s.digestEnabled ? digestFor(data, c.key) : null;
        if (!list.length && !dg && !always) return;
        const digest = dg ? `Overview: ${digestText(dg)}` : '';
        const memories = list.length ? list.map(e => `- ${datedMemory(e)}`).join('\n') : (dg ? '' : `${c.name} has no memories yet.`);
        let tpl = s.injectTemplate || DEFAULT_INJECT_TEMPLATE;
        if (digest && !tpl.includes('{{digest}}')) tpl = tpl.replace('{{memories}}', '{{digest}}\n{{memories}}');
        blocks.push(fill(tpl, { character: c.name, char: c.name, digest, memories }).replace(/\n\s*\n/g, '\n').trim());
        names.push(c.name);
    };

    // Narrator cards have no memories of their own: side characters take their place.
    // The speaker's block is sent even when empty, so the rules apply to them too.
    if (!speaker.excluded && !removedKeys().has(speaker.key)) add(speaker, await recallFor(speaker, entries, query, topK, Number(s.vecRecentAlways) || 0), true);

    if (s.vecIncludeNpcs || speaker.excluded) {
        const others = new Map();
        for (const e of entries) {
            const m = e.memClusters;
            if (m.charKey !== speaker.key && m.kind !== KIND.CARD && !others.has(m.charKey)) others.set(m.charKey, { key: m.charKey, name: m.character, kind: m.kind });
        }
        const npcK = speaker.excluded ? topK : Number(s.vecNpcTopK) || 3;
        for (const c of others.values()) {
            if (!isMentioned(query, c)) continue;
            add(c, await recallFor(c, entries, query, npcK, 1));
        }
    }
    if (!blocks.length) return none;
    const characters = blocks.join('\n\n');
    const wrapper = String(s.injectWrapper ?? DEFAULT_INJECT_WRAPPER);
    const block = !wrapper.trim() ? characters
        : wrapper.includes('{{characters}}') ? fill(wrapper, { characters, character: joinNames(names), char: speaker.name, user: userName() })
        : `${wrapper.trim()}\n${characters}`;
    const who = speaker.excluded ? joinNames(names) : speaker.name;
    const reminder = s.injectReminderOn && String(s.injectReminder || '').trim()
        ? fill(s.injectReminder, { character: who, char: speaker.name, user: userName() }).trim() : '';
    return { block: block.trim(), reminder };
}

/** Generate interceptor: inject the speaker's recalled memories before the prompt is built. */
globalThis.memoryClustersGenerateInterceptor = async function (chat, _contextSize, _abort, type) {
    const s = getSettings();
    try {
        if (!s.enabled || s.activation === ACTIVATION.KEYWORD || type === 'quiet' || !hasChat()) {
            clearInjection();
            return;
        }
        const { block, reminder } = await buildRecall(chat);
        const p = injectionPlacement();
        const { setExtensionPrompt } = SillyTavern.getContext();
        setExtensionPrompt(MODULE, block, p.position, p.depth, false, p.role);
        // The reminder goes at the very end of the chat, so it is fresh when the reply is written.
        setExtensionPrompt(REMINDER_KEY, block ? reminder : '', INJECTION_POSITIONS.in_chat, 0, false, INJECTION_ROLES.system);
        log('Injected recall:', block, reminder ? `\nReminder: ${reminder}` : '');
    } catch (e) {
        console.warn(LOG, 'Recall failed:', e);
        clearInjection();
    }
};

// ─── Maintenance actions ─────────────────────────────────────────────

async function rebuildChat() {
    const store = getStore();
    if (!store) return;
    const ctx = SillyTavern.getContext();
    const replies = (ctx.chat || []).filter(isReply).length;
    let size = 0;
    try {
        const r = await askWithBatchSize(
            `<p>Delete every memory this extension wrote for this chat and read the whole chat again? It has <b>${replies}</b> replies.</p>`,
            replies,
            { okButton: 'Rebuild', cancelButton: 'Cancel' });
        if (!(r.result === ctx.POPUP_RESULT.AFFIRMATIVE || r.result === 1)) return;
        size = r.size;
    } catch {
        if (!window.confirm(`${TITLE}: delete this chat's memories and read the whole chat again?`)) return;
    }
    if (store.bookName && Lore.bookExists(store.bookName)) {
        const ids = new Set(store.batches.map(b => b.id));
        const data = await Lore.loadBook(store.bookName);
        const keys = [...new Set(ourEntries(data).map(e => e.memClusters.charKey))];
        await Lore.mutateBook(store.bookName, async (d) => {
            const back = new Map();   // imported originals that were merged with memories read here: these can't be read again
            for (const e of ourEntries(d)) {
                const m = e.memClusters;
                if (!ids.has(m.batchId) && !(m.sources || []).some(src => ids.has(src.batchId))) continue;
                delete d.entries[e.uid];
                const c = { key: m.charKey, name: m.character, kind: m.kind, filter: e.characterFilter?.names?.[0] };
                for (const src of m.sources || []) if (!src.batchId) back.set(`${c.key}|${norm(src.memory)}`, { c, src });
            }
            const present = new Set(ourEntries(d).map(e => `${e.memClusters.charKey}|${norm(e.memClusters.memory)}`));
            for (const [sig, { c, src }] of back) {
                if (!present.has(sig)) await Lore.addEntry(d, entryFields(c, src, null, { created: src.created, anchor: src.anchor, pos: src.pos }));
            }
            for (const e of digestEntries(d)) if (keys.includes(e.memClusters.charKey)) delete d.entries[e.uid];
        });
        for (const k of keys) await Vec.purgeCollection(getSettings(), collectionKey(k));
    }
    store.batches = [];
    store.skipBefore = 0;
    store.backlog = 'done';
    await saveStore();
    updateUI();
    await runUpdate({ force: true, per: size });
    await offerRegroup();
}

async function deleteMemory(uid) {
    const store = getStore();
    if (!store?.bookName || !Lore.bookExists(store.bookName)) return;
    const ctx = SillyTavern.getContext();
    const data = await Lore.loadBook(store.bookName);
    const entry = data.entries[uid];
    if (!entry?.memClusters) return;
    const m = entry.memClusters;
    const text = m.digest ? digestText(entry) : entryMemory(entry);

    if (getSettings().confirmDelete) {
        const html = `<h3>Delete this memory?</h3>
            <p><b>${escapeHtml(m.character)}</b>${m.digest ? ' (overview)' : ''}:</p>
            <blockquote class="mc-quote">${escapeHtml(text)}</blockquote>
            <p class="mc-warning"><i class="fa-solid fa-triangle-exclamation"></i> This can't be undone. ${escapeHtml(m.character)} will no longer remember this${m.digest ? '' : `, and ${escapeHtml(m.character)}'s overview (unless you edited it) will be rewritten at the next update so it doesn't keep the fact either`}. If the messages it came from are read again (after an edit or a rebuild), it may come back.</p>`;
        const ok = await ctx.callGenericPopup(html, ctx.POPUP_TYPE.CONFIRM, '', { okButton: 'Delete', cancelButton: 'Keep' });
        if (!ok) return;
    }

    await Lore.mutateBook(store.bookName, (d) => {
        if (!d.entries[uid]?.memClusters) return;
        delete d.entries[uid];
        if (!m.digest) {
            for (const e of digestEntries(d)) if (e.memClusters.charKey === m.charKey && !e.memClusters.edited) delete d.entries[e.uid];
        }
    });
    toastr.success(`Deleted ${m.digest ? 'the overview' : 'a memory'} of ${m.character}: "${text.length > 80 ? text.slice(0, 80) + '…' : text}"`, TITLE, { timeOut: 4000 });
    updateUI();
}

// ─── Editing, adding and moving memories ─────────────────────────────

/** The open form ('new' while adding); the browser is not redrawn while one is open. */
let editingUid = null;
/** True while a memory is being dragged. */
let dragging = false;

const HOW_LABELS = { experienced: 'Experienced it', witnessed: 'Saw or overheard it', told: 'Was told' };

function formButtons(saveLabel = 'Save') {
    return `<div class="mc-edit-buttons">
        <div class="menu_button mc-edit-save"><i class="fa-solid fa-check"></i> ${saveLabel}</div>
        <div class="menu_button mc-edit-cancel"><i class="fa-solid fa-xmark"></i> Cancel</div>
    </div>`;
}

/** The fields shared by the edit and add forms. */
function memoryFieldsHtml(v, who) {
    return `
        <label><small>What ${escapeHtml(who)} remembers</small>
        <textarea class="text_pole mc-edit-text" rows="3" placeholder="Write it from what ${escapeHtml(who)} saw, did or was told.">${escapeHtml(v.memory || '')}</textarea></label>
        <div class="mc-edit-row mc-edit-row-even">
            <label title="How the character came to know this.">
                <small>How</small>
                <select class="text_pole mc-edit-how">${Object.entries(HOW_LABELS).map(([k, l]) => `<option value="${k}" ${v.how === k ? 'selected' : ''}>${l}</option>`).join('')}</select>
            </label>
            <label title="Who they saw it from or were told by. Optional.">
                <small>From whom</small>
                <input type="text" class="text_pole mc-edit-source" maxlength="60" value="${escapeHtml(v.source || '')}">
            </label>
        </div>
        <div class="mc-edit-row">
            <label title="1 is trivial, 10 is life-changing. 8 and up shows a star; at or above the always-recall level it is recalled every time.">
                <small>Importance</small>
                <input type="number" class="text_pole mc-edit-importance" min="1" max="10" step="1" value="${clampImportance(v.importance)}">
            </label>
            <label title="The storyline this memory belongs to. Smart recall favours memories from storylines that are active right now.">
                <small>Storyline</small>
                <input type="text" class="text_pole mc-edit-thread" autocomplete="off" maxlength="60" value="${escapeHtml(v.thread || '')}">
            </label>
        </div>
        <div class="mc-edit-row mc-edit-row-even">
            <label title="When this happened in the story, in any form: &quot;Day 3, evening&quot;, &quot;12 Frostmoon 1203&quot;, &quot;the night of the ball&quot;. Sent to the model in front of the memory. Leave empty for none.">
                <small>In-story date</small>
                ${datePickHtml(v.date || '', 'mc-edit-date-sel', 'mc-edit-date')}
            </label>
            <label title="Comma-separated. Used by keyword mode and shown to the memory model; leave empty to pick names from the text.">
                <small>Keywords</small>
                <input type="text" class="text_pole mc-edit-keys" value="${escapeHtml((v.keys || []).join(', '))}">
            </label>
        </div>
        <label class="checkbox_label mc-edit-pin-label" title="Send this memory with every reply, even when recall would not pick it. Use it for plans and facts the character must not lose track of.">
            <input type="checkbox" class="mc-edit-pinned" ${v.pinned ? 'checked' : ''}>
            <span>Always recall</span>
        </label>`;
}

function editFormHtml(e, cast = [], sharedKeys = new Set()) {
    const m = e.memClusters;
    if (m.digest) {
        return `<div class="mc-edit-form" data-mode="edit" data-uid="${e.uid}">
            <label><small>Overview of ${escapeHtml(m.character)}</small>
            <textarea class="text_pole mc-edit-text" rows="6">${escapeHtml(digestText(e))}</textarea></label>
            ${formButtons()}</div>`;
    }
    return `<div class="mc-edit-form" data-mode="edit" data-uid="${e.uid}">
        ${memoryFieldsHtml({ ...m, memory: entryMemory(e) }, m.character)}
        ${shareFieldHtml(cast, m.charKey, sharedKeys)}
        ${formButtons()}</div>`;
}

/** Characters a memory can be added for: the chat's cards (not narrators), side characters with memories, you if tracked. */
function addableCast(data) {
    return [...knownCast(data).values()].sort((a, b) => (a.kind === KIND.CARD ? -1 : 0) - (b.kind === KIND.CARD ? -1 : 0) || a.name.localeCompare(b.name));
}

function addFormHtml(cast, charKey) {
    const fixed = charKey ? cast.find(c => c.key === charKey) : null;
    const picker = fixed ? '' : `
        <div class="mc-edit-row">
            <label><small>Character</small>
                <select class="text_pole mc-add-char">
                    ${cast.map(c => `<option value="${escapeHtml(c.key)}">${escapeHtml(c.name)}${c.kind === KIND.CARD ? '' : c.kind === KIND.USER ? ' (you)' : ' (side character)'}</option>`).join('')}
                    <option value="__new">New side character…</option>
                </select>
            </label>
            <label class="mc-add-newname" style="display:none"><small>Name</small>
                <input type="text" class="text_pole mc-add-name" maxlength="40">
            </label>
        </div>`;
    return `<div class="mc-edit-form mc-add-form" data-mode="add" data-key="${escapeHtml(fixed?.key || '')}">
        ${fixed ? `<small><b>New memory for ${escapeHtml(fixed.name)}</b></small>` : '<small><b>New memory</b></small>'}
        ${picker}
        ${memoryFieldsHtml({ how: 'experienced', importance: 5 }, fixed?.name || 'the character')}
        ${shareFieldHtml(cast, fixed?.key || '')}
        <small class="mc-hint">It's added as the newest memory; move it with the arrows or by dragging.</small>
        ${formButtons('Add')}</div>`;
}

function wireForm(form) {
    // Listen on the form itself: SillyTavern closes the whole drawer on Escape further up.
    form.addEventListener('keydown', (ev) => {
        if (ev.key === 'Escape') { ev.preventDefault(); ev.stopPropagation(); closeEditor(); updateUI(); }
        else if (ev.key === 'Enter' && (ev.ctrlKey || ev.metaKey)) { ev.preventDefault(); ev.stopPropagation(); saveEdit(form); }
    });
    $(form).find('.mc-add-char').on('change', function () {
        $(form).find('.mc-add-newname').toggle(this.value === '__new');
        // The character it is for can't also be in its shared-with list.
        $(form).find('.mc-edit-share-box').each((_, x) => { $(x).closest('label').toggle(x.value !== this.value); if (x.value === this.value) x.checked = false; });
    }).trigger('change');
    $(form).find('.mc-edit-text').trigger('focus');
    form.scrollIntoView({ block: 'nearest' });
    // A form taller than the list: keep its buttons in view.
    form.querySelector('.mc-edit-buttons')?.scrollIntoView({ block: 'nearest' });
}

async function openEditor(uid, anchor) {
    const store = getStore();
    if (!store?.bookName || !Lore.bookExists(store.bookName)) return;
    if (editingUid !== null) closeEditor();
    const data = await Lore.loadBook(store.bookName);
    const e = data.entries[uid];
    if (!e?.memClusters) return;
    editingUid = uid;
    const cast = addableCast(data);
    // Characters holding a copy who are no longer in the cast still show, ticked.
    const mates = shareMates(data, e);
    for (const x of mates) {
        const xm = x.memClusters;
        if (!cast.some(c => c.key === xm.charKey)) cast.push({ key: xm.charKey, name: xm.character, kind: xm.kind, filter: x.characterFilter?.names?.[0] });
    }
    const host = $(anchor).closest('li, .mc-digest');
    host.addClass('mc-editing').hide().after(editFormHtml(e, cast, new Set(mates.map(x => x.memClusters.charKey))));
    wireForm(host.next('.mc-edit-form')[0]);
}

/** Open the add form, for one character (inside its group) or with a character picker (at the top). */
async function openAdd(charKey, anchor) {
    if (!hasChat()) { toastr.info('Open a chat first.', TITLE); return; }
    if (editingUid !== null) closeEditor();
    const store = getStore();
    const data = store?.bookName && Lore.bookExists(store.bookName) ? await Lore.loadBook(store.bookName) : null;
    const cast = addableCast(data);
    if (!charKey && !cast.length && !getSettings().trackNpcs) {
        toastr.info('No character in this chat keeps memories. Turn a card back on under Characters first.', TITLE);
        return;
    }
    editingUid = 'new';
    const html = addFormHtml(cast, charKey);
    let form;
    if (charKey && anchor) {
        const btn = $(anchor).closest('.mc-add');
        btn.addClass('mc-editing').hide().before(html);
        form = btn.prev('.mc-edit-form')[0];
    } else {
        $('#mc_browser').prepend(html);
        form = $('#mc_browser > .mc-edit-form')[0];
    }
    wireForm(form);
}

function closeEditor() {
    $('#mc_browser .mc-edit-form').remove();
    $('#mc_browser .mc-editing').removeClass('mc-editing').show();
    editingUid = null;
}

function readMemoryForm(f, fallbackName) {
    const text = String(f.find('.mc-edit-text').val() || '').trim();
    const how = String(f.find('.mc-edit-how').val() || 'experienced');
    return {
        memory: text,
        how: HOW_LABELS[how] ? how : 'experienced',
        source: String(f.find('.mc-edit-source').val() || '').trim().slice(0, 60),
        importance: clampImportance(f.find('.mc-edit-importance').val()),
        thread: String(f.find('.mc-edit-thread').val() || '').trim().slice(0, 60),
        date: readDatePick(f.find('.mc-date-pick').first()),
        keys: entryKeys({ name: fallbackName }, String(f.find('.mc-edit-keys').val() || '').split(','), text),
        pinned: !!f.find('.mc-edit-pinned').prop('checked'),
    };
}

/** Capitalised keywords double as named things for smart recall. */
function entitiesFromKeys(keys) {
    return cleanEntities(keys.filter(k => /^\p{Lu}/u.test(k)).map(name => ({ name, aliases: [] })));
}

/** Turn always recall on or off for one entry (in keyword mode it becomes an always-on entry). */
function setPinned(e, on) {
    const m = e.memClusters;
    if (on) m.pinned = true; else delete m.pinned;
    e.constant = !!on || (m.kind === KIND.CARD && !!getSettings().cardConstant);
}

function pinMessage(m) {
    return m.pinned
        ? `${m.character} will recall this memory with every reply.`
        : `${m.character} will recall this memory only when it fits the scene.`;
}

async function togglePin(uid) {
    const store = getStore();
    if (!store?.bookName || !Lore.bookExists(store.bookName)) return;
    let m = null;
    await Lore.mutateBook(store.bookName, (d) => {
        const e = d.entries[uid];
        if (!e?.memClusters || e.memClusters.digest) return;
        setPinned(e, !e.memClusters.pinned);
        m = e.memClusters;
    });
    if (!m) { toastr.warning('That memory no longer exists.', TITLE); updateUI(); return; }
    toastr.success(pinMessage(m), TITLE, { timeOut: 3000 });
    updateUI();
}

async function saveEdit(form) {
    if (form.dataset.mode === 'add') return saveAdd(form);
    const store = getStore();
    const uid = Number(form.dataset.uid);
    const f = $(form);
    const text = String(f.find('.mc-edit-text').val() || '').trim();
    if (!store?.bookName || !Lore.bookExists(store.bookName)) { closeEditor(); return; }
    if (!text) {
        toastr.info('A memory can\'t be empty. Use the bin icon to delete it instead.', TITLE);
        return;
    }
    const shareShown = f.find('.mc-edit-share-box').length > 0;
    const shareKeys = readShareBoxes(f);
    const castList = addableCast(await Lore.loadBook(store.bookName));
    const castMap = new Map(castList.map(c => [c.key, c]));
    let result = null;
    let sh = { added: [], removed: [], touched: new Set() };
    await Lore.mutateBook(store.bookName, async (d) => {
        const e = d.entries[uid];
        if (!e?.memClusters) return;
        const m = e.memClusters;
        if (m.digest) {
            if (text === digestText(e)) { result = { unchanged: true, m }; return; }
            m.text = text;
            m.edited = true;
            m.editedAt = Date.now();
            e.content = renderDigest(m.character, text);
            result = { m };
            return;
        }
        const v = readMemoryForm(f, m.character);
        const textChanged = text !== entryMemory(e);
        // Kept copies of a character no longer in the cast stay as they are.
        if (shareShown) {
            for (const x of shareMates(d, e)) if (!castMap.has(x.memClusters.charKey) && f.find(`.mc-edit-share-box[value="${CSS.escape(x.memClusters.charKey)}"]`).prop('checked')) castMap.set(x.memClusters.charKey, { key: x.memClusters.charKey, name: x.memClusters.character, kind: x.memClusters.kind });
            sh = await applySharing(d, e, shareKeys, castMap);
        }
        const shareChanged = sh.added.length + sh.removed.length > 0;
        // Always recall is a setting, not a change to what the memory says.
        const pinChanged = v.pinned !== !!m.pinned;
        if (pinChanged) setPinned(e, v.pinned);
        const same = !textChanged && v.date === (m.date || '') && v.how === m.how && v.source === (m.source || '') && v.importance === clampImportance(m.importance)
            && v.thread === (m.thread || '') && v.keys.join('\n') === (m.keys || []).join('\n');
        if (same) { result = shareChanged ? { m, shareOnly: true } : pinChanged ? { m, pinOnly: true } : { unchanged: true, m }; return; }
        const onlyDate = !textChanged && v.how === m.how && v.source === (m.source || '') && v.importance === clampImportance(m.importance)
            && v.thread === (m.thread || '') && v.keys.join('\n') === (m.keys || []).join('\n');
        if (onlyDate) {
            // Like dating in batches: not an edit, so the memory can still be merged.
            if (v.date) m.date = v.date; else delete m.date;
            delete m.dateGuess;
            e.content = renderContent(m.character, m.memory, m.date);
            for (const k of syncMates(d, e)) sh.touched.add(k);
            result = { m, dateOnly: true };
            return;
        }
        if (v.thread !== (m.thread || '')) m.threadLocked = true;
        Object.assign(m, { memory: text, how: v.how, source: v.source, importance: v.importance, thread: v.thread, keys: v.keys, edited: true, editedAt: Date.now() });
        if (v.date) m.date = v.date; else delete m.date;
        delete m.dateGuess;
        e.content = renderContent(m.character, text, m.date);
        e.comment = `🧠 ${m.character}: ${text.length > TUNING.commentPreview ? text.slice(0, TUNING.commentPreview) + '…' : text}`;
        if (m.kind === KIND.CARD) { e.key = v.keys; e.keysecondary = []; }
        else { e.key = namesOf({ key: m.charKey, name: m.character }); e.keysecondary = v.keys; }
        // The overview may repeat the old wording: drop it so it is rewritten from the edited memories.
        if (textChanged) {
            for (const dg of digestEntries(d)) if (dg.memClusters.charKey === m.charKey && !dg.memClusters.edited) delete d.entries[dg.uid];
        }
        const synced = syncMates(d, e);
        for (const k of synced) sh.touched.add(k);
        result = { m, textChanged, synced: synced.size };
    });
    closeEditor();
    if (!result) { toastr.warning('That memory no longer exists.', TITLE); updateUI(); return; }
    if (result.unchanged) { updateUI(); return; }
    const m = result.m;
    const shareNote = [sh.added.length ? `Now shared with ${sh.added.join(', ')}.` : '', sh.removed.length ? `Taken out of ${sh.removed.join(', ')}'s memories.` : ''].filter(Boolean).join(' ');
    if (sh.touched.size) await indexCharacters(store.bookName, [...sh.touched]);
    if (result.shareOnly) { toastr.success(shareNote, TITLE, { timeOut: 4000 }); updateUI(); return; }
    if (shareNote) toastr.info(shareNote, TITLE, { timeOut: 4000 });
    toastr.success(result.pinOnly ? pinMessage(m)
        : result.dateOnly
        ? (m.date ? `Dated a memory of ${m.character} "${m.date}".` : `Removed the in-story date from a memory of ${m.character}.`)
        : `Saved your edit to ${m.digest ? 'the overview' : 'a memory'} of ${m.character}${result.synced ? ` and to the ${result.synced === 1 ? 'copy' : `${result.synced} copies`} it shares with others` : ''}.`, TITLE, { timeOut: 3000 });
    if (!m.digest && result.textChanged) await indexCharacters(store.bookName, [m.charKey]);
    updateUI();
}

async function saveAdd(form) {
    const f = $(form);
    const store = getStore();
    if (!store) { closeEditor(); return; }
    const existingData = store.bookName && Lore.bookExists(store.bookName) ? await Lore.loadBook(store.bookName) : null;
    const cast = addableCast(existingData);

    // Who it belongs to
    let c = null;
    const key = form.dataset.key || String(f.find('.mc-add-char').val() || '');
    if (key === '__new') {
        const name = String(f.find('.mc-add-name').val() || '').trim();
        if (!name) { toastr.info('Give the new side character a name.', TITLE); return; }
        const n = norm(name);
        if (getCards().some(x => x.excluded && norm(x.name) === n)) { toastr.info(`${name} is set as a narrator and keeps no memories.`, TITLE); return; }
        if (isRemovedName(n)) { toastr.info(`${name} was removed from this chat. Add them again under Characters first.`, TITLE, { timeOut: 5000 }); return; }
        const alias = findAlias(n);
        c = cast.find(x => norm(x.name) === n) || (alias && cast.find(x => x.key === alias.to.key)) || { key: `npc:${n}`, name: name.slice(0, 40), kind: KIND.NPC };
    } else {
        c = cast.find(x => x.key === key) || null;
    }
    if (!c) { toastr.warning('That character is no longer in this chat.', TITLE); return; }

    const v = readMemoryForm(f, c.name);
    if (!v.memory) { toastr.info('Write what the character remembers first.', TITLE); return; }
    const shareKeys = readShareBoxes(f);
    shareKeys.delete(c.key);
    const castMap = new Map(cast.map(x => [x.key, x]));

    const bookName = await ensureChatBook();
    let added = null;
    await Lore.mutateBook(bookName, async (d) => {
        const mine = ourEntries(d).filter(e => e.memClusters.charKey === c.key).sort(byStoryOrder);
        if (mine.some(e => norm(entryMemory(e)) === norm(v.memory))) { added = { dupe: true }; return; }
        // Newest: after the latest read message and after this character's last memory.
        const starts = batchStarts();
        const lastBatch = (getStore()?.batches || []).reduce((x, b) => (!x || b.start > x.start ? b : x), null);
        const last = mine.length ? entryPlace(mine[mine.length - 1], starts) : null;
        let place;
        if (lastBatch && (!last || last.key < lastBatch.start + LAST_FRAC)) place = { anchor: lastBatch.id, frac: LAST_FRAC };
        else if (last) place = placeBetween(last, null, starts);
        else place = { anchor: POS, frac: SillyTavern.getContext().chat.length };
        const fields = entryFields(c, { ...v, entities: entitiesFromKeys(v.keys) }, null, { edited: true, manual: true, ...(v.thread ? { threadLocked: true } : {}) });
        setPlace(fields.memClusters, place, starts);
        const entry = await Lore.addEntry(d, fields);
        for (const dg of digestEntries(d)) if (dg.memClusters.charKey === c.key && !dg.memClusters.edited) delete d.entries[dg.uid];
        const sh = shareKeys.size ? await applySharing(d, entry, shareKeys, castMap) : { added: [], touched: new Set() };
        added = { c, sh };
    });
    if (added?.dupe) { toastr.info(`${c.name} already has that memory.`, TITLE); return; }
    closeEditor();
    toastr.success(`Added a memory for ${c.name}${added.sh.added.length ? `, shared with ${added.sh.added.join(', ')}` : ''}.`, TITLE, { timeOut: 3000 });
    // Keep the new character's group open so the memory is visible.
    openAfterRender = c.key;
    await indexCharacters(bookName, [c.key, ...added.sh.touched]);
    updateUI();
}

// ─── Export and import ───────────────────────────────────────────────
//
// Memories travel as plain data: { type, version, chat, characters: [{ id, name, kind,
// filter, aliases, overview }], threads, memories: [{ who, memory, ... }] }, oldest first.
// Read batches, vectors and merge history belong to their own chat and stay behind, so
// imported memories have no batch: rolling back or rebuilding this chat leaves them alone.

const EXPORT_TYPE = 'starkit-memory-clusters';

/** Memory text without the entry template around it, also when it was edited in the World Info editor. */
function bareMemory(e) {
    const text = entryMemory(e);
    if (text === e.memClusters.memory) return text;
    const [before, after] = renderContent(e.memClusters.character, '\u0001', e.memClusters.date).split('\u0001');
    return after !== undefined && text.length > before.length + after.length && text.startsWith(before) && text.endsWith(after)
        ? text.slice(before.length, text.length - after.length) : text;
}

/** Everything worth taking along from a memory lorebook. `store`: its chat's store, if that chat is open. */
function packMemories(data, chatName, store = null) {
    const starts = store ? batchStarts() : new Map();
    const list = ourEntries(data).sort((a, b) => storyKey(a, starts) - storyKey(b, starts)
        || (a.memClusters.created || 0) - (b.memClusters.created || 0) || a.uid - b.uid);
    const characters = new Map();
    for (const e of [...list, ...digestEntries(data)]) {
        const m = e.memClusters;
        if (!characters.has(m.charKey)) {
            characters.set(m.charKey, { id: m.charKey, name: m.character, kind: m.kind, ...(m.kind === KIND.CARD ? { filter: e.characterFilter?.names?.[0] || m.charKey.replace(/^card:/, '') } : {}), aliases: [] });
        }
        const c = characters.get(m.charKey);
        if (m.digest) c.overview = { text: digestText(e), ...(m.edited ? { edited: true } : {}) };
        // A side character's entries carry its other names as keywords.
        else if (!store && m.kind === KIND.NPC) c.aliases = [...new Set([...c.aliases, ...(e.key || []).filter(k => norm(k) !== norm(m.character))])];
    }
    for (const a of store?.aliases || []) characters.get(a.to.key)?.aliases.push(a.name);
    return {
        type: EXPORT_TYPE,
        version: 1,
        chat: chatName,
        exported: new Date().toISOString(),
        characters: [...characters.values()],
        threads: Object.values(store?.threads || {}).map(t => ({ name: t.name, about: t.about || '' })),
        memories: list.map(e => {
            const m = e.memClusters;
            const out = { who: m.charKey, memory: bareMemory(e), how: m.how, source: m.source, importance: m.importance, thread: m.thread, keys: m.keys, entities: m.entities };
            for (const f of ['date', 'dateGuess', 'pinned', 'edited', 'manual', 'consolidated', 'threadLocked', 'share']) if (m[f]) out[f] = m[f];
            return out;
        }),
    };
}

/** Check and clean data from a file. Returns null if there are no memories in it. */
function readPack(raw, name = '') {
    if (!raw || typeof raw !== 'object') return null;
    // A memory lorebook exported from the World Info editor works too.
    if (raw.entries && typeof raw.entries === 'object') {
        const data = { entries: Object.fromEntries(Object.entries(raw.entries).filter(([, e]) => typeof e?.memClusters?.character === 'string')) };
        return readPack(packMemories(data, name));
    }
    if (raw.type !== EXPORT_TYPE || !Array.isArray(raw.characters) || !Array.isArray(raw.memories)) return null;
    const str = (v, max) => (typeof v === 'string' ? v.replace(/\s+/g, ' ').trim().slice(0, max) : '');
    const characters = raw.characters.filter(c => c && typeof c.id === 'string' && norm(c.name)).map(c => ({
        id: c.id,
        name: str(c.name, 100),
        kind: Object.values(KIND).includes(c.kind) ? c.kind : KIND.NPC,
        filter: str(c.filter, 200),
        aliases: (Array.isArray(c.aliases) ? c.aliases : []).map(a => str(a, 40)).filter(a => norm(a)).slice(0, 10),
        overview: str(c.overview?.text, 20000),
        overviewEdited: !!c.overview?.edited,
        count: 0,
    }));
    const byId = new Map(characters.map(c => [c.id, c]));
    const memories = raw.memories.filter(m => m && byId.has(m.who) && typeof m.memory === 'string' && m.memory.trim())
        .map(m => ({ ...m, memory: m.memory.trim().slice(0, 20000) }));
    for (const m of memories) byId.get(m.who).count++;
    if (!memories.length) return null;
    return {
        chat: str(raw.chat, 200) || name,
        characters: characters.filter(c => c.count),
        threads: (Array.isArray(raw.threads) ? raw.threads : []).map(t => ({ name: str(t?.name, 60), about: str(t?.about, 300) })).filter(t => norm(t.name)),
        memories,
    };
}

/** Save a file. SillyTavern's own helper is used first: TauriTavern makes it work inside the app. */
async function saveFile(text, fileName) {
    for (const path of ['/scripts/utils.js', new URL('../../../utils.js', import.meta.url).href]) {
        let mod = null;
        try { mod = await import(path); } catch { continue; }
        if (typeof mod.download === 'function') return mod.download(text, fileName, 'application/json');
    }
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([text], { type: 'application/json' }));
    a.download = fileName;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 10000);
}

async function exportMemories() {
    if (!hasChat()) { toastr.info('Open a chat first.', TITLE); return; }
    const store = getStore();
    const data = store.bookName && Lore.bookExists(store.bookName) ? await Lore.loadBook(store.bookName) : null;
    if (!ourEntries(data).length) { toastr.info('This chat has no memories to export yet.', TITLE); return; }
    const pack = packMemories(data, String(currentChatId() || ''), store);
    try {
        const result = await saveFile(JSON.stringify(pack, null, 2), sanitizeBookName(`Memories - ${currentChatId()}`) + '.json');
        if (result?.delivered === false) return;   // the app has already said why
        toastr.success(`Exported ${pack.memories.length} ${pack.memories.length === 1 ? 'memory' : 'memories'} of ${joinNames(pack.characters.map(c => c.name))}.`, TITLE, { timeOut: 5000 });
    } catch (e) {
        console.error(LOG, 'Export failed:', e);
        toastr.error(`Could not save the file: ${e?.message || e}`, TITLE);
    }
}

/** Memory lorebooks of other chats, the ones for the open character first. */
function otherMemoryBooks() {
    const s = getSettings();
    const prefix = sanitizeBookName(s.bookPrefix || '');
    const mine = getStore()?.bookName;
    const card = norm(getCards()[0]?.name || '');
    const rank = (n) => (card && norm(n).includes(card) ? 0 : 1);
    return Lore.bookNames().filter(n => n !== mine && (isMemoryBook(n) || (prefix && n.startsWith(prefix))))
        .sort((a, b) => rank(a) - rank(b) || b.localeCompare(a, undefined, { numeric: true }));
}

async function importMemories() {
    if (!hasChat()) { toastr.info('Open the chat that should get the memories first.', TITLE); return; }
    if (running) { toastr.info('Memories are being updated right now. Try again when that is done.', TITLE); return; }
    const ctx = SillyTavern.getContext();
    const chatId = currentChatId();
    const books = otherMemoryBooks();
    const prefix = String(getSettings().bookPrefix || '');
    const shown = ctx.callGenericPopup(`<h3>Import memories</h3>
        <p>Copy memories into this chat from another chat, or from a file you exported. The other chat keeps its own.</p>
        <label for="mc_imp_book">From another chat</label>
        <select id="mc_imp_book" class="text_pole"><option value="">${books.length ? 'Choose a chat…' : 'No other chat has memories'}</option>${books.map(b => `<option value="${escapeHtml(b)}">${escapeHtml(prefix && b.startsWith(prefix) ? b.slice(prefix.length) : b)}</option>`).join('')}</select>
        <p>Or from a file</p>
        <label for="mc_imp_file" class="menu_button" style="width: auto; display: inline-block;"><i class="fa-solid fa-folder-open"></i> <span id="mc_imp_name">Choose a file…</span></label>
        <input id="mc_imp_file" type="file" accept=".json,application/json" hidden>`,
        ctx.POPUP_TYPE.CONFIRM, '', { okButton: 'Next', cancelButton: 'Cancel' });
    const bookSel = document.getElementById('mc_imp_book');
    const fileInput = document.getElementById('mc_imp_file');
    // One or the other: the last one touched counts.
    // (SillyTavern hides file fields, so the label is the button and shows the file's name.)
    const showName = () => { document.getElementById('mc_imp_name').textContent = fileInput.files?.[0]?.name || 'Choose a file…'; };
    bookSel?.addEventListener('change', () => { if (bookSel.value) fileInput.value = ''; showName(); });
    fileInput?.addEventListener('change', () => { if (fileInput.files?.length) bookSel.value = ''; showName(); });
    // Backing out of the file window must not count as cancelling the popup around it.
    fileInput?.addEventListener('cancel', (ev) => ev.stopPropagation());
    if (!await shown) return;
    const file = fileInput?.files?.[0];
    const book = bookSel?.value;
    if (!file && !book) { toastr.info('Choose a chat or a file to import from.', TITLE); return; }
    let pack = null;
    try {
        pack = file ? readPack(JSON.parse(await file.text()), file.name.replace(/\.json$/i, ''))
            : readPack(packMemories(await Lore.loadBook(book), prefix && book.startsWith(prefix) ? book.slice(prefix.length) : book));
    } catch (e) {
        console.warn(LOG, 'Could not read the import:', e);
    }
    if (!pack) { toastr.warning(file ? `"${file.name}" has no memories in it. Choose a file made with "Export".` : 'That chat has no memories to import.', TITLE, { timeOut: 6000 }); return; }
    await askImport(pack, chatId);
}

/** Who a character from another chat is here, if anyone: { target, skip }. */
function matchImported(c, targets) {
    const n = norm(c.name);
    if (c.kind === KIND.CARD) {
        const same = targets.find(t => t.kind === KIND.CARD && t.filter === c.filter);
        if (same) return same;
    }
    // Your persona's memories go to your persona here, whatever its name.
    if (c.kind === KIND.USER) return targets.find(t => t.kind === KIND.USER) || null;
    const alias = findAlias(n);
    return targets.find(t => norm(t.name) === n) || (alias && targets.find(t => t.key === alias.to.key)) || null;
}

/** Ask who gets whose memories and where they go in the story, then import. */
async function askImport(pack, chatId) {
    const ctx = SillyTavern.getContext();
    const store = getStore();
    const data = store.bookName && Lore.bookExists(store.bookName) ? await Lore.loadBook(store.bookName) : null;
    const removed = removedKeys();
    const targets = [...knownCast(data).values()];
    const userKey = `user:${norm(userName())}`;
    if (!removed.has(userKey) && !targets.some(t => t.key === userKey)) targets.push({ key: userKey, name: userName(), kind: KIND.USER });
    const rows = pack.characters.map(c => {
        const match = matchImported(c, targets);
        const n = norm(c.name);
        // Not here yet: they can come in as a side character, unless they get no memories in this chat.
        const blocked = isRemovedName(n) || getCards().some(x => x.excluded && norm(x.name) === n);
        const fresh = !match && !blocked && !targets.some(t => norm(t.name) === n) ? { key: `npc:${n}`, name: c.name.slice(0, 40), kind: KIND.NPC } : null;
        return { c, match, fresh, blocked };
    });
    const hasOwn = ourEntries(data).length > 0;
    const total = pack.memories.length;
    const shown = ctx.callGenericPopup(`<h3>Import memories</h3>
        <p><b>${total}</b> ${total === 1 ? 'memory' : 'memories'} from <b>${escapeHtml(pack.chat || 'a file')}</b>. Choose who gets them in this chat.</p>
        <div class="mc-imp-list">${rows.map((r, i) => `<label for="mc_imp_to_${i}"><b>${escapeHtml(r.c.name)}</b> (${r.c.count} ${r.c.count === 1 ? 'memory' : 'memories'})${r.blocked ? ' <small>gets no memories in this chat</small>' : ''}</label>
            <select id="mc_imp_to_${i}" class="text_pole mc-imp-to">
                ${r.fresh ? `<option value="${escapeHtml(r.fresh.key)}" selected>${escapeHtml(r.fresh.name)} (new side character)</option>` : ''}
                ${targets.map(t => `<option value="${escapeHtml(t.key)}" ${t === r.match ? 'selected' : ''}>${escapeHtml(t.name)} (${KIND_LABEL[t.kind] || ''})</option>`).join('')}
                <option value="" ${!r.fresh && !r.match ? 'selected' : ''}>Don't import</option>
            </select>`).join('')}</div>
        <div ${hasOwn ? '' : 'style="display:none"'}>
            <label for="mc_imp_place">When did they happen?</label>
            <select id="mc_imp_place" class="text_pole">
                <option value="before">Before this chat's memories</option>
                <option value="after">After this chat's memories so far</option>
            </select>
        </div>
        <p><small>Memories a character already has are skipped. Names inside the text of a memory stay as they are.</small></p>`,
        ctx.POPUP_TYPE.CONFIRM, '', { okButton: 'Import', cancelButton: 'Cancel', allowVerticalScrolling: true });
    const selects = rows.map((_, i) => document.getElementById(`mc_imp_to_${i}`));
    const placeSel = document.getElementById('mc_imp_place');
    if (!await shown) return;
    if (currentChatId() !== chatId) { toastr.warning('The chat changed, so nothing was imported.', TITLE); return; }
    if (running) { toastr.info('Memories are being updated right now. Try again when that is done.', TITLE); return; }
    const to = new Map();
    rows.forEach((r, i) => {
        const key = selects[i]?.value;
        const c = key && (targets.find(t => t.key === key) || (r.fresh?.key === key ? r.fresh : null));
        if (c) to.set(r.c.id, c);
    });
    if (!to.size) { toastr.info('Nothing was imported.', TITLE); return; }
    try {
        await runImport(pack, to, placeSel?.value === 'after' ? 'after' : 'before');
    } catch (e) {
        console.error(LOG, 'Import failed:', e);
        toastr.error(`Could not import the memories: ${e?.message || e}`, TITLE);
    }
}

/** Story places for n imported memories, in order: all before the chat's first message, or after everything so far. */
function importPlaces(data, n, where, starts) {
    const keys = ourEntries(data).map(e => entryPlace(e, starts));
    if (where === 'before') {
        // Negative positions: before the first message, after what was imported there earlier.
        const low = keys.map(p => p.key).filter(k => k < 0).reduce((a, b) => Math.max(a, b), -1);
        return Array.from({ length: n }, (_, i) => ({ anchor: POS, frac: low - low * (i + 1) / (n + 1) }));
    }
    const lastBatch = (getStore()?.batches || []).reduce((x, b) => (!x || b.start > x.start ? b : x), null);
    const last = keys.reduce((a, b) => (!a || b.key > a.key ? b : a), null);
    if (lastBatch && (!last || last.key < lastBatch.start + 1)) {
        // At the end of the last read messages, so messages read later still come after them.
        const from = last && last.key >= lastBatch.start ? last.key - lastBatch.start : 0;
        return Array.from({ length: n }, (_, i) => ({ anchor: lastBatch.id, frac: from + (1 - from) * (i + 1) / (n + 1) }));
    }
    const from = last && last.key < Number.MAX_SAFE_INTEGER ? last.key : -1;
    return Array.from({ length: n }, (_, i) => ({ anchor: POS, frac: from + (i + 1) / (n + 1) }));
}

/** Copy the memories of a pack to this chat. `to`: character id in the pack -> character here. */
async function runImport(pack, to, where) {
    const store = getStore();
    // Other names come along when the character is the same one here, unless that name is taken.
    const names = [];
    const taken = new Set([...knownCast(null).values(), ...to.values(), ...getCards()].map(c => norm(c.name)));
    for (const c of pack.characters) {
        const target = to.get(c.id);
        if (!target || norm(target.name) !== norm(c.name)) continue;
        for (const a of c.aliases) {
            if (taken.has(norm(a)) || findAlias(norm(a)) || names.some(x => norm(x.name) === norm(a))) continue;
            names.push({ name: a, to: { key: target.key, name: target.name, kind: target.kind, ...(target.filter ? { filter: target.filter } : {}) } });
        }
    }
    const bookName = await ensureChatBook();
    let added = 0, skipped = 0;
    const touched = new Set();
    const before = store.aliases;
    if (names.length) store.aliases = [...aliasList(), ...names];
    try {
        await Lore.mutateBook(bookName, async (d) => {
            const starts = batchStarts();
            const had = new Set([...ourEntries(d), ...digestEntries(d)].map(e => e.memClusters.charKey));
            const have = new Set(ourEntries(d).map(e => `${e.memClusters.charKey}|${norm(entryMemory(e))}`));
            // A name taken by a side character who is only in this lorebook is not an alias.
            if (names.length) {
                const here = new Set(ourEntries(d).map(e => norm(e.memClusters.character)));
                store.aliases = store.aliases.filter(a => !names.includes(a) || !here.has(norm(a.name)));
            }
            const list = [];
            for (const m of pack.memories) {
                const c = to.get(m.who);
                if (!c) continue;
                const sig = `${c.key}|${norm(m.memory)}`;
                if (have.has(sig)) { skipped++; continue; }
                have.add(sig);
                list.push({ m, c });
            }
            const places = importPlaces(d, list.length, where, starts);
            const shares = new Map();   // share id in the pack -> new one, so importing twice never links the wrong copies
            const created = Date.now();
            const mine = [];
            for (const [i, { m, c }] of list.entries()) {
                const extra = { created: created + i, imported: true };
                for (const f of ['edited', 'manual', 'consolidated', 'threadLocked']) if (m[f] === true) extra[f] = true;
                if (typeof m.share === 'string') {
                    if (!shares.has(m.share)) shares.set(m.share, newId());
                    extra.share = shares.get(m.share);
                }
                const fields = entryFields(c, { ...m, pinned: m.pinned === true, source: typeof m.source === 'string' ? m.source : '' }, null, extra);
                setPlace(fields.memClusters, places[i], starts);
                mine.push(await Lore.addEntry(d, fields));
                touched.add(c.key);
                added++;
            }
            for (const e of mine) if (e.memClusters.share && !shareMates(d, e).length) delete e.memClusters.share;
            for (const a of store.aliases || []) {
                for (const e of ourEntries(d)) if (names.includes(a) && e.memClusters.charKey === a.to.key) setEntryKeys(e, a.to, e.memClusters.keys || []);
            }
            // Overviews of characters who already had memories are written again from all of them.
            for (const key of touched) if (had.has(key)) dropDigest(d, key);
            pack.fresh = new Set([...touched].filter(key => !had.has(key)));
        });
    } catch (e) {
        store.aliases = before;
        throw e;
    }
    // Someone new here takes their overview along: it was written from the same memories.
    for (const c of pack.characters) {
        const target = to.get(c.id);
        if (!c.overview || !target || !pack.fresh.has(target.key) || norm(target.name) !== norm(c.name)) continue;
        if ([...to].filter(([, t]) => t.key === target.key).length > 1) continue;   // several became one
        const mine = ourEntries(await Lore.loadBook(bookName)).filter(e => e.memClusters.charKey === target.key);
        const updatedAt = mine.reduce((mx, e) => Math.max(mx, timeKey(e)), 0);
        const basis = digestBasis(mine);
        await writeDigest(bookName, target, c.overview, updatedAt, basis);
        if (c.overviewEdited) await Lore.mutateBook(bookName, (d) => { const dg = digestFor(d, target.key); if (dg) dg.memClusters.edited = true; });
        else store.digestKept = { ...(store.digestKept || {}), [target.key]: { text: c.overview, basis, updatedAt } };
    }
    const threads = addedThreads(store);
    if (added) for (const t of pack.threads) if (!threads[norm(t.name)]) threads[norm(t.name)] = { name: t.name, about: t.about, created: Date.now() };
    await saveStore();
    const who = joinNames([...new Map([...to.values()].filter(c => touched.has(c.key)).map(c => [c.key, c.name])).values()]);
    const also = skipped ? ` ${skipped} ${skipped === 1 ? 'was' : 'were'} already here.` : '';
    if (added) toastr.success(`Imported ${added} ${added === 1 ? 'memory' : 'memories'} for ${who}.${also}`, TITLE, { timeOut: 5000 });
    else toastr.info(`Nothing new to import.${also}`, TITLE);
    updateUI();
    await indexCharacters(bookName, [...touched]);
}

let openAfterRender = null;

/** Move one memory to a new index in its character's list (0 = earliest). */
async function moveMemory(charKey, uid, toIndex) {
    const store = getStore();
    if (!store?.bookName || !Lore.bookExists(store.bookName)) return false;
    let moved = false;
    await Lore.mutateBook(store.bookName, (d) => {
        const starts = batchStarts();
        const mine = ourEntries(d).filter(e => charKey === ALL_KEY || e.memClusters.charKey === charKey).sort(byStoryOrder);
        const from = mine.findIndex(e => e.uid === uid);
        if (from < 0) return;
        const to = Math.max(0, Math.min(mine.length - 1, toIndex));
        if (to === from) return;
        const [e] = mine.splice(from, 1);
        mine.splice(to, 0, e);
        const before = to > 0 ? entryPlace(mine[to - 1], starts) : null;
        const after = to < mine.length - 1 ? entryPlace(mine[to + 1], starts) : null;
        setPlace(e.memClusters, placeBetween(before, after, starts), starts);
        e.memClusters.moved = true;
        settleOrder(mine, starts);
        moved = true;
    });
    updateUI();
    return moved;
}

async function testLLM() {
    const s = getSettings();
    setConnStatus('loading', 'Testing the memory model…');
    const out = await callLLM('Reply with JSON only.', 'Reply exactly with {"memories":[{"character":"Test","how":"told","source":"","memory":"Test worked.","keys":["test"]}]}');
    const parsed = out ? parseMemories(out) : null;
    if (parsed?.length) setConnStatus('success', `Connected (${getConnectionDisplayName(s)}) and got valid JSON back.`);
    else if (out) setConnStatus('error', `Connected, but the reply was not the expected JSON: ${out.slice(0, 120)}`);
    else setConnStatus('error', 'No reply. See the error notification for details.');
}

async function previewRecall() {
    const ctx = SillyTavern.getContext();
    if (!hasChat()) return;
    const speaker = currentSpeakerCard() || getCards()[0];
    if (!speaker) return;
    let text = '';
    try {
        text = getSettings().activation !== ACTIVATION.KEYWORD ? await buildRecallBlock(ctx.chat, speaker) : '(Keyword mode: SillyTavern\'s World Info decides which entries activate.)';
    } catch (e) {
        text = `Recall failed: ${e.message}`;
    }
    await ctx.callGenericPopup(`<h3>Recall preview: ${escapeHtml(speaker.name)}</h3><pre class="mc-preview">${escapeHtml(text || '(nothing recalled)')}</pre>`, ctx.POPUP_TYPE.TEXT, '', { wide: true, allowVerticalScrolling: true });
}

// ─── Storylines: AI regrouping, summaries, manual assignment ─────────

const NO_THREAD = '__none';
/** Uids picked in the memory list's select mode. */
const selectedUids = new Set();
let selectMode = false;
/** Storyline filter for the memory list: '' = all, NO_THREAD = memories without one, otherwise a normalized name. */
let threadFilter = '';
/** Range selection: the last memory ticked, and whether the next two taps pick a range. */
let rangeAnchor = null;
let rangeMode = false;

function setPicked(box, on) {
    box.checked = on;
    const uid = Number(box.dataset.uid);
    if (on) selectedUids.add(uid); else selectedUids.delete(uid);
    $(box).closest('li').toggleClass('mc-picked', on);
}

/** Popup checkbox state for "keep storylines you set by hand". */
let regroupKeepManual = true;
/** Popup checkbox state for "use / keep the storylines you added". */
let regroupKeepAdded = true;

/** Everything in this chat has been read (nothing unread, no re-reads waiting). */
function buildDone() {
    if (!hasChat() || running) return false;
    const store = getStore();
    if (!store?.batches?.length || !store.bookName || !Lore.bookExists(store.bookName)) return false;
    return planWork({ includeHeld: true }).ranges.length === 0;
}

/** Storylines in the order they first come up: [{ key, name, list, characters }]. */
function collectThreads(entries) {
    const map = new Map();
    for (const e of [...entries].sort(byStoryOrder)) {
        const t = (e.memClusters.thread || '').trim();
        if (!t) continue;
        const k = norm(t);
        if (!map.has(k)) map.set(k, { key: k, name: t, list: [], characters: new Set() });
        const g = map.get(k);
        g.list.push(e);
        g.characters.add(e.memClusters.character);
    }
    // Storylines you added (or described) yourself, listed even before any memory is in them.
    const added = Object.entries(getStore()?.threads || {}).sort((a, b) => (a[1].created || 0) - (b[1].created || 0));
    for (const [k, t] of added) {
        if (!map.has(k)) map.set(k, { key: k, name: t.name, list: [], characters: new Set() });
        map.get(k).added = true;
        map.get(k).about = t.about || '';
    }
    return [...map.values()];
}

function threadSig(list) {
    return Vec.hashText(list.map(e => `${e.uid}:${e.memClusters.date || ''}:${entryMemory(e)}`).join('\n'));
}

function memoryLine(e) {
    const m = e.memClusters;
    const how = m.how === 'told' ? `told${m.source ? ` by ${m.source}` : ''}` : m.how === 'witnessed' ? `saw${m.source ? ` ${m.source}` : ' it'}` : 'experienced it';
    return `[${m.character}, ${how}${m.date ? `, ${m.date}` : ''}] ${entryMemory(e)}`;
}

function parseAssign(raw) {
    const v = parseJsonLoose(raw);
    if (!v || typeof v !== 'object') return null;
    const out = new Map();
    const a = v.assign ?? v.assignments;
    if (Array.isArray(a)) {
        for (const x of a) if (x && (x.id ?? x.n) != null && typeof (x.storyline ?? x.thread) === 'string') out.set(String(x.id ?? x.n), x.storyline ?? x.thread);
    } else if (a && typeof a === 'object') {
        for (const [k, t] of Object.entries(a)) if (typeof t === 'string') out.set(String(k), t);
    }
    return out.size ? out : null;
}

/** Take the work flag so updates wait while a storyline job runs. */
async function withJob(label, fn) {
    if (running) { toastr.info('The memory model is busy. Try again when the current update is done.', TITLE); return; }
    running = true;
    updateButtons();
    setStatus(label);
    try {
        return await fn();
    } catch (e) {
        if (e?.message === ABORTED) notify('warning', 'Stopped.');
        else { console.error(LOG, e); toastr.error(`${label.replace(/…$/, '')} failed: ${e?.message || e}`, TITLE); }
    } finally {
        running = false;
        setStatus('');
        updateButtons();
        updateUI();
        if (rerunWanted) { rerunWanted = false; scheduleUpdate(); }
    }
}

/** Storylines you added yourself: { key: { name, about, created } } (they exist even with no memories yet). */
function addedThreads(store = getStore()) {
    if (!store) return {};
    if (!store.threads || typeof store.threads !== 'object') store.threads = {};
    return store.threads;
}

/**
 * Sort memories into storylines with the memory model.
 * fromScratch: ignore every current storyline name (only the ones you added are offered) and
 * replace all storylines, hand-set ones included. Nothing changes unless every request succeeds.
 */
async function regroupStorylines({ ask = true, fromScratch = false } = {}) {
    const store = getStore();
    if (!hasChat() || !store?.bookName || !Lore.bookExists(store.bookName)) { toastr.info('No memories to regroup yet.', TITLE); return; }
    if (running) { toastr.info('The memory model is busy. Try again when the current update is done.', TITLE); return; }
    const s = getSettings();
    const data = await Lore.loadBook(store.bookName);
    const all = ourEntries(data).sort(byStoryOrder);
    if (!all.length) { toastr.info('No memories to regroup yet.', TITLE); return; }
    const manual = fromScratch ? [] : all.filter(e => e.memClusters.threadLocked);
    const chunk = Math.max(10, Number(s.regroupChunk) || TUNING.regroupChunk);
    const added = Object.values(addedThreads(store));

    if (ask) {
        const ctx = SillyTavern.getContext();
        regroupKeepManual = true;
        regroupKeepAdded = true;
        const unread = planWork({ includeHeld: true }).ranges.reduce((a, r) => a + r.turns, 0);
        const requests = Math.ceil(all.length / chunk);
        const html = `<h3>${fromScratch ? 'Rebuild storylines from scratch?' : 'Regroup memories by storyline?'}</h3>
            ${fromScratch
                ? `<p>Every storyline is cleared and the memory model sorts all <b>${all.length}</b> memories into new storylines, in story order, without seeing the current names. Storylines you set by hand are replaced too, and all storyline summaries are deleted.</p>`
                : `<p>The memory model reads all <b>${all.length}</b> memories in story order and puts each into a storyline, merging storylines that are really the same plot and splitting ones that mix unrelated plots.</p>`}
            <p>This takes <b>${requests}</b> ${requests === 1 ? 'request' : 'requests'} to the memory model (${chunk} memories per request). If any request fails, nothing is changed.</p>
            ${added.length ? `<label class="checkbox_label"><input type="checkbox" id="mc_regroup_added" checked> <span>Use the storylines you added (${added.map(t => escapeHtml(t.name)).join(', ')})</span></label>` : ''}
            ${manual.length ? `<label class="checkbox_label"><input type="checkbox" id="mc_regroup_keep" checked> <span>Keep the storylines you set by hand (${manual.length} ${manual.length === 1 ? 'memory' : 'memories'}); only ${all.length - manual.length} will be regrouped</span></label>` : ''}
            ${unread ? `<p><small>${unread} ${unread === 1 ? 'reply hasn\'t' : 'replies haven\'t'} been read for memories yet. Their memories get storylines when they are read, from the names in use then.</small></p>` : ''}
            ${fromScratch ? '' : '<p><small>Storyline summaries that no longer match their memories are marked out of date; you can update them afterwards.</small></p>'}`;
        const ok = await ctx.callGenericPopup(html, ctx.POPUP_TYPE.CONFIRM, '', { okButton: fromScratch ? 'Rebuild' : 'Regroup', cancelButton: 'Cancel' });
        if (!ok) return;
    }
    const keep = manual.length ? regroupKeepManual : false;
    const useAdded = added.length ? regroupKeepAdded : false;

    await withJob(fromScratch ? 'Rebuilding storylines…' : 'Regrouping memories by storyline…', async () => {
        const todo = all.filter(e => !(keep && e.memClusters.threadLocked));
        const canon = new Map();   // norm -> spelling
        const addName = (t) => {
            let v = String(t).trim();
            // "Name: description" or "Name (…)" echoed back for a known storyline: keep the name.
            for (const name of canon.values()) {
                if (v.length > name.length && v.toLowerCase().startsWith(name.toLowerCase()) && /^\s*[:(—–-]/.test(v.slice(name.length))) { v = name; break; }
            }
            const k = norm(v);
            if (k && !canon.has(k)) canon.set(k, v.slice(0, 60));
            return canon.get(k);
        };
        const about = new Map();
        if (useAdded) for (const t of added) { addName(t.name); if (t.about) about.set(norm(t.name), t.about); }
        for (const e of manual) if (keep && e.memClusters.thread) addName(e.memClusters.thread);
        const current = fromScratch ? [] : [...new Set(all.map(e => e.memClusters.thread).filter(Boolean))];

        const assigned = new Map();   // uid -> name
        const parts = Math.ceil(todo.length / chunk);
        for (let p = 0; p < parts; p++) {
            const part = todo.slice(p * chunk, (p + 1) * chunk);
            setStatus(`${fromScratch ? 'Rebuilding storylines' : 'Regrouping memories by storyline'} (${p + 1} of ${parts})…`);
            const prompt = fill(s.regroupPrompt || DEFAULT_REGROUP_PROMPT, {
                known: canon.size ? [...canon.entries()].map(([k, t]) => `- ${t}${about.get(k) ? `: ${about.get(k)}` : ''}`).join('\n') : '(none yet)',
                current: current.length ? current.map(t => `- ${t}`).join('\n') : '(none)',
                memories: part.map((e, i) => `${i + 1}. ${memoryLine(e)}`).join('\n'),
                misc: TUNING.miscThread,
            });
            const raw = await callLLM(s.systemPrompt || DEFAULT_SYSTEM_PROMPT, prompt, { failMessage: `${fromScratch ? 'Rebuilding' : 'Regrouping'} failed; nothing was changed.` });
            if (!raw) return;
            const map = parseAssign(raw);
            if (!map) {
                console.warn(LOG, 'Could not parse regroup reply:', raw);
                toastr.error('The memory model did not reply with the expected JSON. Nothing was changed. (Turn on debug logging to see the reply.)', TITLE, { timeOut: 8000 });
                return;
            }
            part.forEach((e, i) => {
                const t = map.get(String(i + 1));
                if (typeof t === 'string' && t.trim()) assigned.set(e.uid, addName(t));
            });
        }
        if (!assigned.size) { toastr.warning('The memory model assigned no storylines. Nothing was changed.', TITLE); return; }

        // Old name -> the new name most of its memories went to, for the batches' active storylines.
        const votes = new Map();
        for (const e of todo) {
            const old = norm(e.memClusters.thread || '');
            const nw = assigned.get(e.uid);
            if (!old || !nw) continue;
            if (!votes.has(old)) votes.set(old, new Map());
            votes.get(old).set(nw, (votes.get(old).get(nw) || 0) + 1);
        }
        const rename = new Map([...votes].map(([old, m]) => [old, [...m].sort((a, b) => b[1] - a[1])[0][0]]));

        let changed = 0;
        await Lore.mutateBook(store.bookName, (d) => {
            for (const e of ourEntries(d)) {
                const m = e.memClusters;
                if (keep && m.threadLocked) continue;
                const name = assigned.get(e.uid) ?? (fromScratch ? '' : null);
                if (name === null) continue;
                if ((m.thread || '') !== name) changed++;
                m.thread = name;
                if (!keep) delete m.threadLocked;
            }
        });
        if (fromScratch) {
            store.threadSummaries = {};
            if (!useAdded) store.threads = {};
        }
        // Each batch's active storylines: those of its own memories now; otherwise the old names mapped across.
        const after = ourEntries(await Lore.loadBook(store.bookName));
        const byBatch = new Map();
        for (const e of after) {
            const m = e.memClusters;
            if (!m.thread || !m.batchId) continue;
            if (!byBatch.has(m.batchId)) byBatch.set(m.batchId, new Set());
            byBatch.get(m.batchId).add(m.thread);
        }
        for (const b of store.batches) {
            const own = byBatch.get(b.id);
            if (own?.size) b.activeThreads = [...own];
            else if (fromScratch) b.activeThreads = [];
            else if (b.activeThreads?.length) b.activeThreads = [...new Set(b.activeThreads.map(t => rename.get(norm(t)) || t))];
        }
        store.regroupedAt = Date.now();
        await saveStore();
        const count = new Set(assigned.values()).size;
        notify('success', `${fromScratch ? 'Rebuilt storylines' : 'Regrouped'}: ${assigned.size} memories in ${count} ${count === 1 ? 'storyline' : 'storylines'} (${changed} changed).`, { timeOut: 5000 });
        log('Regroup result:', Object.fromEntries([...assigned].map(([u, n]) => [u, n])));
    });
}

/** Clear every storyline (no request to the memory model). */
async function resetStorylines() {
    const store = getStore();
    if (!hasChat() || !store?.bookName || !Lore.bookExists(store.bookName)) return;
    if (running) { toastr.info('The memory model is busy. Try again when the current update is done.', TITLE); return; }
    const data = await Lore.loadBook(store.bookName);
    const withThread = ourEntries(data).filter(e => e.memClusters.thread).length;
    const added = Object.values(addedThreads(store));
    const sums = Object.keys(store.threadSummaries || {}).length;
    const ctx = SillyTavern.getContext();
    regroupKeepAdded = true;
    const html = `<h3>Reset all storylines?</h3>
        <p>This takes every memory out of its storyline (${withThread} ${withThread === 1 ? 'memory' : 'memories'}, including storylines you set by hand), deletes ${sums} storyline ${sums === 1 ? 'summary' : 'summaries'}, and clears which storylines are active. The memories themselves are kept.</p>
        ${added.length ? `<label class="checkbox_label"><input type="checkbox" id="mc_regroup_added" checked> <span>Keep the storylines you added, empty (${added.map(t => escapeHtml(t.name)).join(', ')})</span></label>` : ''}
        <p class="mc-warning"><i class="fa-solid fa-triangle-exclamation"></i> This can't be undone. Use "Rebuild from scratch" afterwards to have the memory model sort them again, or assign storylines yourself.</p>`;
    const ok = await ctx.callGenericPopup(html, ctx.POPUP_TYPE.CONFIRM, '', { okButton: 'Reset', cancelButton: 'Cancel' });
    if (!ok) return;
    await Lore.mutateBook(store.bookName, (d) => {
        for (const e of ourEntries(d)) { e.memClusters.thread = ''; delete e.memClusters.threadLocked; }
    });
    store.threadSummaries = {};
    if (!(added.length && regroupKeepAdded)) store.threads = {};
    for (const b of store.batches) b.activeThreads = [];
    threadFilter = '';
    await saveStore();
    toastr.success(`Reset storylines: ${withThread} ${withThread === 1 ? 'memory' : 'memories'} cleared.`, TITLE, { timeOut: 4000 });
    updateUI();
}

/** Add a storyline of your own (it can be empty until memories are put in it). */
async function addStoryline(name, about) {
    const store = getStore();
    if (!store) return null;
    const clean = String(name || '').trim().slice(0, 60);
    if (!clean) return null;
    const k = norm(clean);
    const data = store.bookName && Lore.bookExists(store.bookName) ? await Lore.loadBook(store.bookName) : null;
    const existing = collectThreads(ourEntries(data)).find(t => t.key === k);
    const threads = addedThreads(store);
    if (existing && (threads[k] || existing.list.length)) return { exists: existing.name };
    threads[k] = { name: clean, about: String(about || '').trim().slice(0, 300), created: Date.now() };
    await saveStore();
    return { name: clean };
}

/** Remove a storyline: its memories lose it, and its summary and description go. */
async function removeStoryline(key) {
    const store = getStore();
    if (!store) return;
    const data = store.bookName && Lore.bookExists(store.bookName) ? await Lore.loadBook(store.bookName) : null;
    const t = collectThreads(ourEntries(data)).find(x => x.key === key);
    if (!t) return;
    const ctx = SillyTavern.getContext();
    if (t.list.length) {
        const ok = await ctx.callGenericPopup(`<h3>Remove the storyline "${escapeHtml(t.name)}"?</h3><p>Its ${t.list.length} ${t.list.length === 1 ? 'memory keeps' : 'memories keep'} everything else but no longer ${t.list.length === 1 ? 'belongs' : 'belong'} to a storyline. Its summary is deleted.</p>`, ctx.POPUP_TYPE.CONFIRM, '', { okButton: 'Remove', cancelButton: 'Cancel' });
        if (!ok) return;
        await Lore.mutateBook(store.bookName, (d) => {
            for (const e of ourEntries(d)) if (norm(e.memClusters.thread || '') === key) { e.memClusters.thread = ''; delete e.memClusters.threadLocked; }
        });
    }
    delete addedThreads(store)[key];
    if (store.threadSummaries) delete store.threadSummaries[key];
    for (const b of store.batches) if (b.activeThreads?.length) b.activeThreads = b.activeThreads.filter(x => norm(x) !== key);
    if (threadFilter === key) threadFilter = '';
    await saveStore();
    toastr.success(`Removed the storyline "${t.name}".`, TITLE, { timeOut: 3000 });
    updateUI();
}

/** Save a summary you wrote or edited. */
async function saveThreadSummary(key, text) {
    const store = getStore();
    if (!store) return;
    const data = store.bookName && Lore.bookExists(store.bookName) ? await Lore.loadBook(store.bookName) : null;
    const t = collectThreads(ourEntries(data)).find(x => x.key === key);
    if (!t) return;
    store.threadSummaries = store.threadSummaries || {};
    const clean = String(text || '').trim();
    if (!clean) delete store.threadSummaries[key];
    else {
        const prev = store.threadSummaries[key];
        store.threadSummaries[key] = {
            name: t.name,
            text: clean,
            // A summary you write yourself counts as up to date with the memories it was written against.
            sig: prev && prev.text === clean ? prev.sig : threadSig(t.list),
            count: t.list.length,
            updated: Date.now(),
            edited: true,
        };
    }
    await saveStore();
    toastr.success(clean ? `Saved the summary of "${t.name}".` : `Deleted the summary of "${t.name}".`, TITLE, { timeOut: 3000 });
}

/** After a whole-chat read finishes, offer to regroup. */
async function offerRegroup() {
    if (!getSettings().offerRegroup || !buildDone()) return;
    const store = getStore();
    const data = await Lore.loadBook(store.bookName);
    if (ourEntries(data).length < 2) return;
    const ctx = SillyTavern.getContext();
    const ok = await ctx.callGenericPopup(`<h3>${TITLE}</h3><p>The whole chat has been read. Regroup its memories by storyline now?</p><p><small>You can also do this later from Storylines → "Regroup with AI". This question can be turned off there.</small></p>`, ctx.POPUP_TYPE.CONFIRM, '', { okButton: 'Regroup…', cancelButton: 'Not now' });
    if (ok) await regroupStorylines();
}

async function summarizeThread(key) {
    const store = getStore();
    if (!store?.bookName || !Lore.bookExists(store.bookName)) return;
    const s = getSettings();
    const data = await Lore.loadBook(store.bookName);
    const t = collectThreads(ourEntries(data)).find(x => x.key === key);
    if (!t || !t.list.length) { toastr.info('That storyline has no memories yet, so there is nothing to summarize.', TITLE); return; }
    if (store.threadSummaries?.[key]?.edited) {
        const ctx = SillyTavern.getContext();
        const ok = await ctx.callGenericPopup(`<h3>Replace your summary?</h3><p>The summary of <b>${escapeHtml(t.name)}</b> was written or edited by you. Writing a new one from the memories replaces it.</p>`, ctx.POPUP_TYPE.CONFIRM, '', { okButton: 'Replace', cancelButton: 'Keep mine' });
        if (!ok) return;
    }
    await withJob(`Summarizing "${t.name}"…`, async () => {
        let list = t.list;
        if (list.length > TUNING.threadSummaryMax) {
            const keepIds = new Set([...list].sort((a, b) => (b.memClusters.importance || 5) - (a.memClusters.importance || 5)).slice(0, TUNING.threadSummaryMax).map(e => e.uid));
            list = list.filter(e => keepIds.has(e.uid));
        }
        const words = Number(s.threadSummaryWords) || 250;
        const prompt = fill(s.threadSummaryPrompt || DEFAULT_THREAD_SUMMARY_PROMPT, {
            storyline: t.name,
            memories: list.map(e => `- ${memoryLine(e)}`).join('\n'),
            words,
        });
        const raw = await callLLM(s.systemPrompt || DEFAULT_SYSTEM_PROMPT, prompt, { failMessage: `Could not summarize "${t.name}".` });
        if (!raw) return;
        const text = Smart.limitWords(cleanReply(raw).replace(/^```\w*|```$/g, '').trim().replace(/[ \t]+/g, ' '), Math.round(words * 1.5)).trim();
        if (!text) return;
        store.threadSummaries = store.threadSummaries || {};
        store.threadSummaries[key] = { name: t.name, text, sig: threadSig(t.list), count: t.list.length, updated: Date.now() };
        await saveStore();
        notify('success', `Wrote the summary of "${t.name}".`, { timeOut: 3000 });
    });
}

async function renameThread(key) {
    const store = getStore();
    if (!store?.bookName || !Lore.bookExists(store.bookName)) return;
    const data = await Lore.loadBook(store.bookName);
    const threads = collectThreads(ourEntries(data));
    const t = threads.find(x => x.key === key);
    if (!t) return;
    const ctx = SillyTavern.getContext();
    const input = await ctx.callGenericPopup(`<h3>Rename storyline</h3><p>New name for <b>${escapeHtml(t.name)}</b>. Use the name of another storyline to merge them.</p>`, ctx.POPUP_TYPE.INPUT, t.name, { okButton: 'Rename', cancelButton: 'Cancel' });
    if (typeof input !== 'string') return;
    const name = input.trim().slice(0, 60);
    if (!name || name === t.name) return;
    const target = threads.find(x => x.key === norm(name) && x.key !== key);
    const finalName = target ? target.name : name;
    await Lore.mutateBook(store.bookName, (d) => {
        for (const e of ourEntries(d)) if (norm(e.memClusters.thread || '') === key) e.memClusters.thread = finalName;
    });
    for (const b of store.batches) if (b.activeThreads?.length) b.activeThreads = [...new Set(b.activeThreads.map(x => (norm(x) === key ? finalName : x)))];
    const sums = store.threadSummaries || {};
    if (sums[key]) {
        if (!target || !sums[target.key]) sums[norm(finalName)] = { ...sums[key], name: finalName };
        delete sums[key];
    }
    const added = addedThreads(store);
    if (added[key]) {
        const nk = norm(finalName);
        if (!added[nk]) added[nk] = { ...added[key], name: finalName };
        else if (!added[nk].about && added[key].about) added[nk].about = added[key].about;
        delete added[key];
    }
    if (threadFilter === key) threadFilter = norm(finalName);
    await saveStore();
    toastr.success(target ? `Merged "${t.name}" into "${finalName}".` : `Renamed "${t.name}" to "${finalName}".`, TITLE, { timeOut: 3000 });
    updateUI();
}

/** Set the in-story date of memories ('' removes it). Not counted as an edit: they can still be merged. */
async function assignDate(uids, date) {
    const store = getStore();
    if (!store?.bookName || !Lore.bookExists(store.bookName) || !uids.length) return 0;
    const value = cleanDate(date);
    let n = 0;
    await Lore.mutateBook(store.bookName, (d) => {
        for (const uid of uids) {
            const e = d.entries[uid];
            const m = e?.memClusters;
            if (!m || m.digest) continue;
            const auto = entryMemory(e) === m.memory;   // content not hand-edited in the World Info editor
            if (value) m.date = value; else delete m.date;
            delete m.dateGuess;
            if (auto) e.content = renderContent(m.character, m.memory, m.date);
            n++;
        }
    });
    return n;
}

// ─── In-story dates: order, pickers, renaming ────────────────────────

const NEW_DATE = '__new';
const NO_DATE = '__nodate';
let datesInUse = [];          // in date order
let dateCounts = new Map();   // date -> memories with exactly that date
let dateFilter = '';

/** Dates in use: story order of first appearance, or the order you set. */
function orderedDates(entries) {
    const story = [];
    const seen = new Set();
    for (const e of [...entries].sort(byStoryOrder)) {
        const d = e.memClusters.date;
        if (d && !seen.has(d)) { seen.add(d); story.push(d); }
    }
    const saved = (getStore()?.dateOrder || []).filter(d => seen.has(d));
    if (!saved.length) return story;
    const out = [...saved];
    story.forEach((d, i) => {
        if (out.includes(d)) return;
        // A date not in your order goes after the date that comes before it in the story.
        let at = -1;
        for (let k = i - 1; k >= 0 && at < 0; k--) at = out.indexOf(story[k]);
        out.splice(at + 1, 0, d);
    });
    return out;
}

function dateOptions(current, { none = 'No date' } = {}) {
    const list = current && !datesInUse.includes(current) ? [...datesInUse, current] : datesInUse;
    return `<option value="">${escapeHtml(none)}</option>`
        + list.map(d => `<option value="${escapeHtml(d)}" ${d === current ? 'selected' : ''}>${escapeHtml(d)}</option>`).join('')
        + `<option value="${NEW_DATE}">New date…</option>`;
}

/** A dropdown of the dates in use, with "New date…" to type one. */
function datePickHtml(value, selClass = '', inputClass = '') {
    return `<div class="mc-date-pick">
        <select class="text_pole mc-date-sel ${selClass}">${dateOptions(value)}</select>
        <input type="text" class="text_pole mc-date-new ${inputClass}" autocomplete="off" maxlength="60" placeholder="e.g. Day 3, evening" style="display:none">
    </div>`;
}

function readDatePick(box) {
    const v = String(box.find('.mc-date-sel').val() || '');
    return v === NEW_DATE ? cleanDate(box.find('.mc-date-new').val()) : cleanDate(v);
}

/** Dates in use, in date order, for the pickers, the filter and the Dates section. */
function refreshDateList(entries) {
    datesInUse = orderedDates(entries);
    dateCounts = new Map();
    for (const e of entries) if (e.memClusters.date) dateCounts.set(e.memClusters.date, (dateCounts.get(e.memClusters.date) || 0) + 1);
    if (dateFilter && dateFilter !== NO_DATE && !dateCounts.has(dateFilter)) dateFilter = '';
    const pick = $('#mc_date_pick');
    if (pick.length && pick.val() !== NEW_DATE) {
        const cur = pick.val();
        pick.html(dateOptions('', { none: 'Choose a date…' }));
        if (datesInUse.includes(cur)) pick.val(cur);
    }
    const undated = entries.filter(e => !e.memClusters.date).length;
    $('#mc_date_filter').html(`<option value="">All dates</option><option value="${NO_DATE}">No date (${undated})</option>`
        + datesInUse.map(d => `<option value="${escapeHtml(d)}">${escapeHtml(d)} (${dateCounts.get(d)})</option>`).join('')).val(dateFilter);
    renderDates(entries);
}

function renderDates(entries) {
    const box = $('#mc_dates');
    if (!box.length || box.find('.mc-date-form').length) return;
    $('#mc_dates_story, #mc_dates_number').prop('disabled', datesInUse.length < 2);
    if (!hasChat()) { box.html('<small>Open a chat to see its dates.</small>'); return; }
    if (!datesInUse.length) { box.html(`<small>No memory has an in-story date yet.${entries.length ? ' Set one in a memory\'s editor, or with Select in the memory list.' : ''}</small>`); return; }
    box.html(datesInUse.map((d, i) => {
        const n = dateCounts.get(d) || 0;
        const k = escapeHtml(d);
        return `<div class="mc-date-row" data-date="${k}">
            <span class="mc-move">
                <i class="fa-solid fa-chevron-up mc-date-up ${i === 0 ? 'mc-off' : ''}" title="Earlier"></i>
                <i class="fa-solid fa-chevron-down mc-date-down ${i === datesInUse.length - 1 ? 'mc-off' : ''}" title="Later"></i>
            </span>
            <span class="mc-date-name"><small class="mc-date">${k}</small> <small>${n} ${n === 1 ? 'memory' : 'memories'}</small></span>
            <i class="fa-solid fa-pen mc-date-rename" title="Change this date on all ${n} ${n === 1 ? 'memory' : 'memories'}"></i>
            <i class="fa-solid fa-filter mc-date-show" title="Show only these memories"></i>
            <i class="fa-regular fa-calendar-xmark mc-date-del" title="Take this date off all ${n} ${n === 1 ? 'memory' : 'memories'}"></i>
        </div>`;
    }).join(''));
}

/** Change one date to another everywhere: memories, merged ranges, merged originals, carried dates. */
async function renameDate(from, to) {
    const store = getStore();
    if (!store?.bookName || !Lore.bookExists(store.bookName) || !from) return null;
    const value = cleanDate(to);
    if (value === from) return { n: 0, ranges: 0 };
    const map = (d) => {
        if (!d) return d;
        if (d === from) return value;
        if (!d.includes(' – ')) return d;
        const parts = d.split(' – ').map(x => (x.trim() === from ? value : x.trim())).filter(Boolean);
        if (!parts.length) return '';
        return parts[0] === parts[parts.length - 1] ? parts[0] : `${parts[0]} – ${parts[parts.length - 1]}`;
    };
    let n = 0, ranges = 0;
    await Lore.mutateBook(store.bookName, (data) => {
        for (const e of ourEntries(data)) {
            const m = e.memClusters;
            for (const src of m.sources || []) if (src.date) { const v = map(src.date); if (v) src.date = v; else delete src.date; }
            if (!m.date) continue;
            const v = map(m.date);
            if (v === m.date) continue;
            if (m.date === from) n++; else ranges++;
            const auto = entryMemory(e) === m.memory;
            if (v) m.date = v; else delete m.date;
            delete m.dateGuess;
            if (auto) e.content = renderContent(m.character, m.memory, m.date);
        }
    });
    for (const c of store.carryDates || []) c.date = map(c.date);
    store.carryDates = (store.carryDates || []).filter(c => c.date);
    if (store.dateOrder?.length) {
        store.dateOrder = store.dateOrder.map(map).filter((d, i, a) => d && a.indexOf(d) === i);
    }
    if (dateFilter === from) dateFilter = value || '';
    await saveStore();
    return { n, ranges, merged: !!value && dateCounts.has(value) };
}

async function moveDate(date, dir) {
    const store = getStore();
    const i = datesInUse.indexOf(date);
    const j = i + dir;
    if (!store || i < 0 || j < 0 || j >= datesInUse.length) return;
    const order = [...datesInUse];
    [order[i], order[j]] = [order[j], order[i]];
    store.dateOrder = order;
    await saveStore();
    updateUI();
}

async function setDateOrder(mode) {
    const store = getStore();
    if (!store) return;
    if (mode === 'story') delete store.dateOrder;
    else store.dateOrder = [...datesInUse].sort((a, b) => a.localeCompare(b, undefined, { numeric: true, sensitivity: 'base' }));
    await saveStore();
    toastr.success(mode === 'story' ? 'Dates are in story order again.' : 'Dates sorted by their numbers.', TITLE, { timeOut: 2500 });
    updateUI();
}

function openRenameDate(date, row) {
    closeDateForm();
    const n = dateCounts.get(date) || 0;
    $(row).addClass('mc-editing').hide().after(`<div class="mc-date-form mc-edit-form">
        <label><small>Change "${escapeHtml(date)}" on all ${n} ${n === 1 ? 'memory' : 'memories'} to</small>
        <input type="text" class="text_pole mc-date-to" autocomplete="off" maxlength="60" value="${escapeHtml(date)}"></label>
        <small class="mc-hint">Typing a date already in use combines the two. Merged memories dated from or to it are changed too. Leave it empty to take the date off.</small>
        ${formButtons('Change')}</div>`);
    const form = $(row).next('.mc-date-form')[0];
    const save = async () => {
        const to = cleanDate($(form).find('.mc-date-to').val());
        if (!to) { closeDateForm(); return clearDateEverywhere(date); }
        const r = await renameDate(date, to);
        closeDateForm();
        if (r && (r.n || r.ranges)) {
            toastr.success(`Changed ${r.n} ${r.n === 1 ? 'memory' : 'memories'} from "${date}" to "${to}"${r.ranges ? `, and ${r.ranges} merged ${r.ranges === 1 ? 'range' : 'ranges'}` : ''}${r.merged ? `; it is now one date with the memories already dated "${to}"` : ''}.`, TITLE, { timeOut: 4000 });
        }
        updateUI();
    };
    form.addEventListener('keydown', (ev) => {
        if (ev.key === 'Escape') { ev.preventDefault(); ev.stopPropagation(); closeDateForm(); updateUI(); }
        else if (ev.key === 'Enter') { ev.preventDefault(); ev.stopPropagation(); save(); }
    });
    $(form).find('.mc-edit-save').on('click', (ev) => { ev.preventDefault(); save(); });
    $(form).find('.mc-edit-cancel').on('click', (ev) => { ev.preventDefault(); closeDateForm(); updateUI(); });
    $(form).find('.mc-date-to').trigger('focus').trigger('select');
}

function closeDateForm() {
    $('#mc_dates .mc-date-form').remove();
    $('#mc_dates .mc-editing').removeClass('mc-editing').show();
}

async function clearDateEverywhere(date) {
    const n = dateCounts.get(date) || 0;
    const ctx = SillyTavern.getContext();
    if (getSettings().confirmDelete) {
        const ok = await ctx.callGenericPopup(`<h3>Take "${escapeHtml(date)}" off ${n} ${n === 1 ? 'memory' : 'memories'}?</h3><p>The memories are kept, without a date. Merged memories dated from or to it keep their other date.</p>`, ctx.POPUP_TYPE.CONFIRM, '', { okButton: 'Remove date', cancelButton: 'Cancel' });
        if (!ok) { updateUI(); return; }
    }
    const r = await renameDate(date, '');
    if (r) toastr.success(`Took the date "${date}" off ${r.n} ${r.n === 1 ? 'memory' : 'memories'}${r.ranges ? ` and ${r.ranges} merged ${r.ranges === 1 ? 'range' : 'ranges'}` : ''}.`, TITLE, { timeOut: 3500 });
    updateUI();
}

/** Put memories in a storyline ('' removes it). Marks them as set by hand. */
async function assignThread(uids, name) {
    const store = getStore();
    if (!store?.bookName || !Lore.bookExists(store.bookName) || !uids.length) return 0;
    const data = await Lore.loadBook(store.bookName);
    const existing = collectThreads(ourEntries(data)).find(x => x.key === norm(name));
    const finalName = name ? (existing ? existing.name : name.trim().slice(0, 60)) : '';
    let n = 0;
    await Lore.mutateBook(store.bookName, (d) => {
        for (const uid of uids) {
            const m = d.entries[uid]?.memClusters;
            if (!m || m.digest) continue;
            m.thread = finalName;
            m.threadLocked = true;
            n++;
        }
    });
    return { n, name: finalName };
}

function renderThreads(data) {
    const box = $('#mc_threads');
    if (!box.length) return;
    // Don't redraw under an open storyline form; it is redrawn when the form closes.
    if (box.find('.mc-thread-form').length) return;
    const store = getStore();
    const entries = hasChat() && data ? ourEntries(data) : [];
    const has = entries.length > 0;
    $('#mc_regroup, #mc_rebuild_threads').prop('disabled', !has || running);
    $('#mc_reset_threads').prop('disabled', !hasChat() || running);
    $('#mc_thread_add').prop('disabled', !hasChat());
    $('#mc_regroup_hint').toggle(!has);
    if (!hasChat()) { box.html('<small>Open a chat to see its storylines.</small>'); refreshThreadFilter([]); refreshDateList([]); return; }
    const threads = collectThreads(entries);
    refreshThreadFilter(threads);
    refreshDateList(entries);
    const none = entries.filter(e => !e.memClusters.thread).length;
    const active = activeThreadSet();
    const sums = store.threadSummaries || {};
    const openKeys = new Set(box.find('details.mc-thread[open]').map((_, el) => el.dataset.key).get());
    if (openThreadAfterRender) { openKeys.add(openThreadAfterRender); openThreadAfterRender = null; }
    box.html(threads.map(t => {
        const sum = sums[t.key];
        const stale = sum && t.list.length && sum.sig !== threadSig(t.list);
        const k = escapeHtml(t.key);
        return `<details class="mc-thread" data-key="${k}" ${openKeys.has(t.key) ? 'open' : ''}>
            <summary><b>${escapeHtml(t.name)}</b>${active.has(Smart.normText(t.name).trim()) ? ' <small class="mc-active">active</small>' : ''} <small>· ${t.list.length ? `${t.list.length} ${t.list.length === 1 ? 'memory' : 'memories'} · ${[...t.characters].map(escapeHtml).join(', ')}` : 'no memories yet'}${t.added ? ' · <i class="fa-solid fa-user-plus" title="added or described by you"></i>' : ''}</small></summary>
            <div class="mc-thread-body">
                ${t.about ? `<div class="mc-thread-about"><small>${escapeHtml(t.about)}</small></div>` : ''}
                ${sum ? `<div class="mc-thread-summary">${escapeHtml(sum.text).replace(/\n+/g, '<br>')}</div>
                    <small>${sum.edited ? '<i class="fa-solid fa-user-pen"></i> Written or edited by you. ' : ''}${stale ? '<i class="fa-solid fa-triangle-exclamation"></i> Out of date: its memories changed since this was written.' : sum.edited ? '' : `Written from ${sum.count} ${sum.count === 1 ? 'memory' : 'memories'}.`}</small>`
                    : `<small>${t.list.length ? 'No summary yet.' : 'Put memories in it with Select in the memory list, or regroup with AI: it is offered as a storyline to use.'}</small>`}
                <div class="mc-buttons">
                    ${t.list.length ? `<div class="menu_button mc-thread-sum" data-key="${k}" title="One request to the memory model"><i class="fa-solid fa-feather"></i> ${sum ? 'Update summary' : 'Write summary'}</div>` : ''}
                    <div class="menu_button mc-thread-edit" data-key="${k}" title="Edit the summary and description yourself"><i class="fa-solid fa-pen"></i> ${sum ? 'Edit' : 'Write it yourself'}</div>
                    ${t.list.length ? `<div class="menu_button mc-thread-show" data-key="${k}"><i class="fa-solid fa-filter"></i> Show memories</div>` : ''}
                    <div class="menu_button mc-thread-rename" data-key="${k}"><i class="fa-solid fa-i-cursor"></i> Rename / merge</div>
                    ${sum ? `<div class="menu_button mc-thread-copy" data-key="${k}"><i class="fa-solid fa-copy"></i> Copy</div>` : ''}
                    <div class="menu_button mc-thread-remove" data-key="${k}" title="Take its memories out of it and remove it"><i class="fa-solid fa-trash-can"></i> Remove</div>
                </div>
            </div>
        </details>`;
    }).join('') + (none ? `<small>${none} ${none === 1 ? 'memory has' : 'memories have'} no storyline. <span class="mc-link mc-thread-show" data-key="${NO_THREAD}">Show ${none === 1 ? 'it' : 'them'}</span></small>` : '') || '<small>No storylines yet.</small>');
}

let openThreadAfterRender = null;

function closeThreadForm() {
    $('#mc_threads .mc-thread-form').remove();
    $('#mc_threads .mc-editing').removeClass('mc-editing').show();
}

function wireThreadForm(form, onSave) {
    form.addEventListener('keydown', (ev) => {
        if (ev.key === 'Escape') { ev.preventDefault(); ev.stopPropagation(); closeThreadForm(); updateUI(); }
        else if (ev.key === 'Enter' && (ev.ctrlKey || ev.metaKey)) { ev.preventDefault(); ev.stopPropagation(); onSave(); }
    });
    $(form).find('.mc-thread-save').on('click', (ev) => { ev.preventDefault(); onSave(); });
    $(form).find('.mc-thread-cancel').on('click', (ev) => { ev.preventDefault(); closeThreadForm(); updateUI(); });
    $(form).find('input, textarea').first().trigger('focus');
    form.scrollIntoView({ block: 'nearest' });
}

function openAddThread() {
    if (!hasChat()) return;
    closeThreadForm();
    $('#mc_threads').prepend(`<div class="mc-thread-form mc-edit-form">
        <small><b>New storyline</b></small>
        <label><small>Name</small><input type="text" class="text_pole mc-thread-name" maxlength="60" placeholder="e.g. The Silver Key"></label>
        <label title="Optional. Shown to the memory model when it regroups, so it knows what belongs here."><small>What it's about (optional)</small>
            <textarea class="text_pole mc-thread-about" rows="2" maxlength="300" placeholder="e.g. Who stole the key from the vault, and why"></textarea></label>
        ${formButtons('Add')}</div>`);
    const form = $('#mc_threads .mc-thread-form')[0];
    $(form).find('.mc-edit-save').addClass('mc-thread-save').removeClass('mc-edit-save');
    $(form).find('.mc-edit-cancel').addClass('mc-thread-cancel').removeClass('mc-edit-cancel');
    wireThreadForm(form, async () => {
        const name = String($(form).find('.mc-thread-name').val() || '').trim();
        if (!name) { toastr.info('Give the storyline a name.', TITLE); return; }
        const r = await addStoryline(name, $(form).find('.mc-thread-about').val());
        if (r?.exists) { toastr.info(`There is already a storyline called "${r.exists}".`, TITLE); return; }
        if (!r) return;
        closeThreadForm();
        openThreadAfterRender = norm(r.name);
        toastr.success(`Added the storyline "${r.name}".`, TITLE, { timeOut: 3000 });
        updateUI();
    });
}

async function openEditThread(key, anchor) {
    const store = getStore();
    if (!store) return;
    closeThreadForm();
    const data = store.bookName && Lore.bookExists(store.bookName) ? await Lore.loadBook(store.bookName) : null;
    const t = collectThreads(ourEntries(data)).find(x => x.key === key);
    if (!t) return;
    const sum = store.threadSummaries?.[key];
    const body = $(anchor).closest('.mc-thread-body');
    body.addClass('mc-editing').hide().after(`<div class="mc-thread-form mc-edit-form" data-key="${escapeHtml(key)}">
        <label title="Optional. Shown to the memory model when it regroups."><small>What it's about (optional)</small>
            <textarea class="text_pole mc-thread-about" rows="2" maxlength="300">${escapeHtml(t.about || '')}</textarea></label>
        <label><small>Summary of ${escapeHtml(t.name)}</small>
            <textarea class="text_pole mc-thread-text" rows="8" placeholder="Write what happened in this storyline, in order.">${escapeHtml(sum?.text || '')}</textarea></label>
        <small class="mc-hint">Leave the summary empty to delete it.</small>
        ${formButtons()}</div>`);
    const form = body.next('.mc-thread-form')[0];
    $(form).find('.mc-edit-save').addClass('mc-thread-save').removeClass('mc-edit-save');
    $(form).find('.mc-edit-cancel').addClass('mc-thread-cancel').removeClass('mc-edit-cancel');
    $(form).find('.mc-thread-text').trigger('focus');
    wireThreadForm(form, async () => {
        const about = String($(form).find('.mc-thread-about').val() || '').trim().slice(0, 300);
        const text = String($(form).find('.mc-thread-text').val() || '');
        const added = addedThreads(store);
        if (about !== (t.about || '')) {
            if (about || added[key]) added[key] = { ...(added[key] || { created: Date.now() }), name: t.name, about };
            await saveStore();
        }
        if (text.trim() !== (sum?.text || '')) await saveThreadSummary(key, text);
        closeThreadForm();
        openThreadAfterRender = key;
        updateUI();
    });
}

function refreshThreadFilter(threads) {
    const sel = $('#mc_thread_filter');
    if (!sel.length) return;
    if (threadFilter && threadFilter !== NO_THREAD && !threads.some(t => t.key === threadFilter)) threadFilter = '';
    sel.html(`<option value="">All storylines</option><option value="${NO_THREAD}">No storyline</option>` + threads.map(t => `<option value="${escapeHtml(t.key)}">${escapeHtml(t.name)}</option>`).join(''));
    sel.val(threadFilter);
    $('#mc_thread_names').html(threads.map(t => `<option value="${escapeHtml(t.name)}"></option>`).join(''));
}

function passesFilter(e) {
    if (dateFilter && (dateFilter === NO_DATE ? !!e.memClusters.date : e.memClusters.date !== dateFilter)) return false;
    if (!threadFilter) return true;
    const t = norm(e.memClusters.thread || '');
    return threadFilter === NO_THREAD ? !t : t === threadFilter;
}

/** Date order first (undated last), story order within a date. */
function byDateOrder(a, b) {
    const ia = a.memClusters.date ? datesInUse.indexOf(a.memClusters.date) : Infinity;
    const ib = b.memClusters.date ? datesInUse.indexOf(b.memClusters.date) : Infinity;
    return (ia === ib ? 0 : ia < ib ? -1 : 1) || byStoryOrder(a, b);
}

/** Rows of a list, with a heading wherever the date changes when sorted by date. */
function listRows(list, opts) {
    const byDate = getSettings().browserSort === 'date';
    let last = null;
    return list.map((e, i) => {
        const d = e.memClusters.date || '';
        const head = byDate && d !== last ? `<li class="mc-date-head"><small><i class="fa-regular fa-calendar"></i> ${d ? escapeHtml(d) : 'No date'}</small></li>` : '';
        last = d;
        return head + memoryLi(e, i, list.length, opts);
    }).join('');
}

function renderAssignBar() {
    const bar = $('#mc_assign_bar');
    $('#mc_select_toggle').toggleClass('mc-on', selectMode).html(selectMode ? '<i class="fa-solid fa-check-double"></i> Done selecting' : '<i class="fa-regular fa-square-check"></i> Select');
    bar.toggle(selectMode);
    $('#mc_selected_count').text(selectedUids.size);
    $('#mc_select_range').toggleClass('mc-on', rangeMode);
    $('#mc_range_hint').toggle(rangeMode).text(rangeAnchor === null ? 'Tap the first memory of the range…' : '…now tap the last one.');
    $('#mc_assign_go, #mc_assign_clear, #mc_date_go, #mc_date_clear').toggleClass('disabled', !selectedUids.size);
}

// ─── UI ──────────────────────────────────────────────────────────────

function setStatus(text) {
    $('#mc_busy').text(text || '');
}

function setConnStatus(type, message) {
    const el = $('#mc_conn_status');
    el.removeClass('success error loading').addClass(type).text(message).show();
    if (type !== 'loading') setTimeout(() => el.fadeOut(), 10_000);
}

function updateButtons() {
    $('#mc_run').prop('disabled', running);
    $('#mc_stop').prop('disabled', !running);
}

function loadSettingsIntoUI() {
    const s = getSettings();
    $('#mc_settings [data-setting]').each(function () {
        const key = this.dataset.setting;
        if (this.type === 'checkbox') this.checked = !!s[key];
        else $(this).val(s[key]);
    });
    if (s.ollamaModel && !$(`#mc_ollama_model option[value="${CSS.escape(s.ollamaModel)}"]`).length) {
        $('#mc_ollama_model').append(`<option value="${escapeHtml(s.ollamaModel)}">${escapeHtml(s.ollamaModel)}</option>`).val(s.ollamaModel);
    }
    refreshConditionalUI();
}

function refreshConditionalUI() {
    const s = getSettings();
    $('.mc-conn-block').hide();
    $(`.mc-conn-block[data-source="${s.connectionSource}"]`).show();
    $('.mc-vec-block').hide();
    $(`.mc-vec-block[data-source="${s.vecSource}"]`).show();
    $('.mc-only-vector').toggle(s.activation === ACTIVATION.VECTOR);
    $('.mc-only-smart').toggle(s.activation === ACTIVATION.SMART);
    $('.mc-only-recall').toggle(s.activation !== ACTIVATION.KEYWORD);
    $('.mc-only-keyword').toggle(s.activation === ACTIVATION.KEYWORD);
    $('.mc-only-fixed').toggle(s.bookMode === 'fixed');
    $('.mc-only-perchat').toggle(s.bookMode !== 'fixed');
    $('#mc_inject_depth_row').toggle(s.injectPosition === 'in_chat');
    $('#mc_wi_depth_row').toggle(Number(s.wiPosition) === 4);
    if (s.connectionSource === SOURCE.PROFILE) {
        const sel = document.getElementById('mc_profile');
        if (sel && !sel.dataset.populated) {
            sel.dataset.populated = '1';
            populateProfileDropdown(sel, s.connectionProfileId);
        }
    }
}

let uiTimer = null;
function updateUI() {
    clearTimeout(uiTimer);
    uiTimer = setTimeout(renderStatus, 150);
}

// ─── Characters with memories ────────────────────────────────────────

const KIND_LABEL = { [KIND.CARD]: 'card', [KIND.NPC]: 'side character', [KIND.USER]: 'you' };

/** Everyone with memories in this chat, and everyone added by hand, with their counts. */
function charListRows(data) {
    const rows = new Map();
    const removed = removedKeys();
    for (const e of ourEntries(data)) {
        const m = e.memClusters;
        if (!rows.has(m.charKey)) rows.set(m.charKey, { key: m.charKey, name: m.character, kind: m.kind, count: 0, overview: false });
        rows.get(m.charKey).count++;
    }
    for (const e of digestEntries(data)) {
        const r = rows.get(e.memClusters.charKey);
        if (r) r.overview = true;
    }
    for (const c of getStore()?.addedChars || []) {
        if (!rows.has(c.key) && !removed.has(c.key)) rows.set(c.key, { key: c.key, name: c.name, kind: c.kind, count: 0, overview: false });
    }
    for (const r of rows.values()) r.added = (getStore()?.addedChars || []).some(c => c.key === r.key && !c.kept);
    const rank = { [KIND.CARD]: 0, [KIND.USER]: 1, [KIND.NPC]: 2 };
    return [...rows.values()].sort((a, b) => (rank[a.kind] ?? 3) - (rank[b.kind] ?? 3) || a.name.localeCompare(b.name));
}

function renderCharList(data) {
    const box = $('#mc_char_list');
    if (!box.length) return;
    if (!hasChat()) { box.html('<small>Open a chat to see who has memories.</small>'); $('#mc_add_char').prop('disabled', true); return; }
    $('#mc_add_char').prop('disabled', false);
    const open = new Set(box.find('details.mc-cm[open]').map((_, el) => el.dataset.key).get());
    const rows = charListRows(data);
    const removed = removedChars();
    const pairs = likelySamePairs(data);
    box.html(pairs.map(p => `
        <div class="mc-cm-hint" data-a="${escapeHtml(p.a.key)}" data-b="${escapeHtml(p.b.key)}">
            <span><i class="fa-solid fa-people-arrows"></i> <b>${escapeHtml(p.a.name)}</b> and <b>${escapeHtml(p.b.name)}</b> may be the same person.</span>
            <button class="menu_button mc-cm-hint-yes">Combine…</button>
            <button class="menu_button mc-cm-hint-no" title="Don't suggest these two again">Not the same</button>
        </div>`).join('') + (rows.length ? rows.map(r => `
        <details class="mc-cm" data-key="${escapeHtml(r.key)}" ${open.has(r.key) ? 'open' : ''}>
            <summary title="Settings for ${escapeHtml(r.name)}">
                <span class="mc-cm-name"><b>${escapeHtml(r.name)}</b> <small>${KIND_LABEL[r.kind] || ''}${r.added ? ' · added' : ''}</small></span>
                <span class="mc-cm-count">${r.count} ${r.count === 1 ? 'memory' : 'memories'}</span>
                <i class="fa-solid fa-gear mc-cm-gear" aria-hidden="true"></i>
            </summary>
            <div class="mc-cm-body">
                ${aliasHtml(r)}
                <button class="menu_button mc-cm-same" title="The memory model made two characters out of one person? Put ${escapeHtml(r.name)} and the other one together"><i class="fa-solid fa-people-arrows"></i> Same person as…</button>
                <button class="menu_button mc-cm-clear" ${r.count || r.overview ? '' : 'disabled'} title="Delete all of ${escapeHtml(r.name)}'s memories and keep ${escapeHtml(r.name)} in this list"><i class="fa-solid fa-eraser"></i> Clear all memories</button>
                <button class="menu_button mc-cm-remove" title="Delete ${escapeHtml(r.name)}'s memories and stop saving new ones in this chat"><i class="fa-solid fa-user-minus"></i> Remove</button>
            </div>
        </details>`).join('') : '<small>No character has memories in this chat yet.</small>') +
        (removed.length ? `<small class="mc-cm-removed">Removed from this chat, so they get no new memories: ${removed.map(r => `<b>${escapeHtml(r.name)}</b>`).join(', ')}. Add one again to bring them back.</small>` : ''));
}

function aliasHtml(r) {
    const also = aliasList().filter(a => a.to.key === r.key);
    if (!also.length) return '';
    return `<small class="mc-cm-aliases">Also called: ${also.map(a => `<span class="mc-cm-alias">${escapeHtml(a.name)} <i class="fa-solid fa-xmark mc-cm-alias-del" role="button" data-name="${escapeHtml(a.name)}" title="Take this name off ${escapeHtml(r.name)}: someone called ${escapeHtml(a.name)} becomes a separate character in new messages"></i></span>`).join(' ')}</small>`;
}

// ─── One person, two characters ──────────────────────────────────────

/** Everyone who can be combined: the list, plus cards and others without memories yet. */
function combinable(data) {
    const all = new Map(charListRows(data).map(r => [r.key, r]));
    for (const c of knownCast(data).values()) if (!all.has(c.key)) all.set(c.key, { key: c.key, name: c.name, kind: c.kind, count: 0, overview: false });
    return [...all.values()];
}

function pairKey(a, b) {
    return [a, b].sort().join('|');
}

/** Number of single-letter changes between two names, counted up to `max`. */
function editDistance(a, b, max) {
    if (Math.abs(a.length - b.length) > max) return max + 1;
    let row = Array.from({ length: b.length + 1 }, (_, i) => i);
    for (let i = 1; i <= a.length; i++) {
        const next = [i];
        for (let j = 1; j <= b.length; j++) next[j] = Math.min(row[j] + 1, next[j - 1] + 1, row[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
        row = next;
    }
    return row[b.length];
}

/** Words of a name for comparing: "The Captain" and "captain" are the same. */
function nameWords(name) {
    return Smart.words(norm(name)).filter(w => !['the', 'a', 'an'].includes(w));
}

function namesLookAlike(a, b) {
    const x = nameWords(a), y = nameWords(b);
    if (!x.length || !y.length) return false;
    // One name holds the other: "Gorin" and "Captain Gorin".
    const [short, long] = x.length <= y.length ? [x, y] : [y, x];
    if (short.every(w => long.includes(w))) return true;
    // A spelling slip: "Seraphina" and "Serafina".
    const p = x.join(' '), q = y.join(' ');
    const len = Math.min(p.length, q.length);
    const max = len >= 8 ? 2 : len >= 5 ? 1 : 0;
    return max > 0 && editDistance(p, q, max) <= max;
}

/**
 * Pairs in this chat that may be one person: their names look alike, or the memory
 * model itself noted one name as a nickname of the other. Only ever a suggestion,
 * since "Mary" and "Mary Ann" can be two people. At least one is a side character.
 */
function likelySamePairs(data) {
    if (!data) return [];
    const people = combinable(data);
    const dismissed = new Set(getStore()?.notSame || []);
    const noted = new Set();
    const byName = new Map(people.map(c => [norm(c.name), c]));
    for (const e of ourEntries(data)) {
        for (const ent of e.memClusters.entities || []) {
            const main = byName.get(norm(ent.name));
            if (!main) continue;
            for (const other of ent.aliases || []) {
                const c = byName.get(norm(other));
                if (c && c !== main) noted.add(pairKey(main.key, c.key));
            }
        }
    }
    const out = [];
    for (let i = 0; i < people.length; i++) {
        for (let j = i + 1; j < people.length; j++) {
            const a = people[i], b = people[j];
            if (a.kind !== KIND.NPC && b.kind !== KIND.NPC) continue;
            const key = pairKey(a.key, b.key);
            if (dismissed.has(key)) continue;
            if (noted.has(key) || namesLookAlike(a.name, b.name)) out.push({ a, b });
        }
    }
    return out.slice(0, 5);
}

/** Ask who a character is the same as and which name stays, then combine them. */
async function askCombine(key, otherKey = '') {
    const { store, data, row: listed } = await charListTarget(key);
    const people = store ? combinable(data) : [];
    const row = listed || people.find(c => c.key === key);
    if (!row) { updateUI(); return; }
    // A card or your persona can't be folded into another one: one of the two must be a side character.
    const options = people.filter(c => c.key !== key && (row.kind === KIND.NPC || c.kind === KIND.NPC));
    if (!options.length) { toastr.info(`There is no other character in this chat to combine ${row.name} with.`, TITLE); return; }
    let other = options.find(c => c.key === otherKey) || options.find(c => namesLookAlike(c.name, row.name)) || options[0];
    let keep = null;
    const ctx = SillyTavern.getContext();
    const label = (c) => `${escapeHtml(c.name)} (${KIND_LABEL[c.kind] || ''}, ${c.count} ${c.count === 1 ? 'memory' : 'memories'})`;
    const shown = ctx.callGenericPopup(`<h3>Combine two characters</h3>
        <p>Use this when the memory model made two characters out of one person.</p>
        <label for="mc_same_other"><b>${escapeHtml(row.name)}</b> is the same person as</label>
        <select id="mc_same_other" class="text_pole">${options.map(c => `<option value="${escapeHtml(c.key)}" ${c === other ? 'selected' : ''}>${label(c)}</option>`).join('')}</select>
        <label for="mc_same_keep">Name to keep</label>
        <select id="mc_same_keep" class="text_pole"></select>
        <p id="mc_same_info"></p>
        <p class="mc-warning"><i class="fa-solid fa-triangle-exclamation"></i> The two can't be taken apart again afterwards.</p>`,
        ctx.POPUP_TYPE.CONFIRM, '', { okButton: 'Combine', cancelButton: 'Cancel' });
    const otherSel = document.getElementById('mc_same_other');
    const keepSel = document.getElementById('mc_same_keep');
    const showInfo = () => {
        const gone = keep === row ? other : row;
        const info = document.getElementById('mc_same_info');
        if (info) info.textContent = `All memories go to ${keep.name}. "${gone.name}" becomes another name for ${keep.name}, so new memories under it go there too.`;
    };
    const showNames = () => {
        // The card or persona always keeps its own name; otherwise the one with more memories is suggested.
        const fixed = [row, other].find(c => c.kind !== KIND.NPC);
        keep = fixed || (other.count > row.count ? other : row);
        if (keepSel) {
            keepSel.innerHTML = [row, other].map(c => `<option value="${escapeHtml(c.key)}" ${c === keep ? 'selected' : ''}>${escapeHtml(c.name)}</option>`).join('');
            keepSel.disabled = !!fixed;
        }
        showInfo();
    };
    otherSel?.addEventListener('change', () => { other = options.find(c => c.key === otherSel.value) || other; showNames(); });
    keepSel?.addEventListener('change', () => { keep = keepSel.value === row.key ? row : other; showInfo(); });
    showNames();
    if (!await shown) return;
    await combineCharacters(keep === row ? other : row, keep);
}

/** Give all of `from`'s memories to `to`, and make its name another name for `to` in this chat. */
async function combineCharacters(from, to) {
    const store = getStore();
    if (!store) return;
    if (running) { toastr.info('Memories are being updated right now. Try again when that is done.', TITLE); return; }
    if (editingUid !== null) closeEditor();
    const filter = getCards().find(c => c.key === to.key)?.filter || (to.kind === KIND.CARD ? to.key.replace(/^card:/, '') : undefined);
    const target = { key: to.key, name: to.name, kind: to.kind, ...(filter ? { filter } : {}) };
    // Names first: the entries below get them as keywords. Names of the one that goes move along.
    const aliases = aliasList()
        .filter(a => norm(a.name) !== norm(to.name) && norm(a.name) !== norm(from.name))
        .map(a => (a.to.key === from.key || a.to.key === to.key ? { ...a, to: target } : a));
    if (norm(from.name) !== norm(to.name)) aliases.push({ name: from.name, to: target });
    const before = store.aliases;
    store.aliases = aliases;

    let moved = 0;
    try {
        if (store.bookName && Lore.bookExists(store.bookName)) {
            await Lore.mutateBook(store.bookName, (d) => {
                moved = 0;
                const have = new Map(ourEntries(d).filter(e => e.memClusters.charKey === to.key).map(e => [norm(entryMemory(e)), e]));
                for (const e of ourEntries(d)) {
                    const m = e.memClusters;
                    if (norm(m.source) === norm(from.name) && m.source) m.source = to.name;
                    if (m.charKey !== from.key) continue;
                    moved++;
                    const memory = entryMemory(e);
                    // Both had the same memory (often one they "shared"): keep one, with your settings from both.
                    const twin = have.get(norm(memory));
                    if (twin) {
                        const t = twin.memClusters;
                        if (m.edited && !t.edited) { t.edited = true; t.editedAt = m.editedAt; }
                        if (m.pinned) setPinned(twin, true);
                        t.importance = Math.max(clampImportance(t.importance), clampImportance(m.importance));
                        delete d.entries[e.uid];
                        continue;
                    }
                    const auto = memory === m.memory;   // content not hand-edited in the World Info editor
                    Object.assign(m, { charKey: to.key, character: to.name, kind: to.kind });
                    if (auto) e.content = renderContent(to.name, memory, m.date);
                    e.comment = memoryComment(to.name, memory);
                    e.constant = !!m.pinned || (to.kind === KIND.CARD && !!getSettings().cardConstant);
                    have.set(norm(memory), e);
                }
                // Other names count as keywords for everything this character has.
                for (const e of ourEntries(d)) if (e.memClusters.charKey === to.key) setEntryKeys(e, target, e.memClusters.keys || []);
                // A memory they shared only with each other is no longer shared.
                for (const e of ourEntries(d)) if (e.memClusters.share && !shareMates(d, e).length) delete e.memClusters.share;
                // Overviews: one you wrote is kept (both, if you wrote both); the others are written again from all memories.
                const mineDg = digestFor(d, to.key), fromDg = digestFor(d, from.key);
                if (fromDg?.memClusters.edited) {
                    const text = mineDg?.memClusters.edited ? `${digestText(mineDg)} ${digestText(fromDg)}` : digestText(fromDg);
                    if (mineDg) delete d.entries[mineDg.uid];
                    Object.assign(fromDg.memClusters, { charKey: to.key, character: to.name, kind: to.kind, text });
                    delete fromDg.memClusters.basis;
                    fromDg.content = renderDigest(to.name, text);
                    fromDg.comment = `🧠 ${to.name}: overview`;
                    setEntryKeys(fromDg, target, []);
                    fromDg.key = namesOf(target);
                } else {
                    if (fromDg) delete d.entries[fromDg.uid];
                    dropDigest(d, to.key);
                }
            });
        }
    } catch (e) {
        store.aliases = before;
        console.error(LOG, 'Combining characters failed:', e);
        toastr.error(`Could not combine ${from.name} with ${to.name}: ${e?.message || e}`, TITLE);
        return;
    }
    store.addedChars = (store.addedChars || []).filter(c => c.key !== from.key);
    // Someone without memories would drop out of the list; the one you kept stays.
    if (to.kind === KIND.NPC && !store.addedChars.some(c => c.key === to.key)) store.addedChars.push({ key: to.key, name: to.name, kind: to.kind, kept: true });
    for (const field of ['digestKept', 'digestFailed']) if (store[field]) { delete store[field][from.key]; delete store[field][to.key]; }
    store.notSame = (store.notSame || []).filter(k => !k.split('|').includes(from.key));
    await saveStore();
    invalidateOrder();
    toastr.success(`${from.name} is now ${to.name}: moved ${moved} ${moved === 1 ? 'memory' : 'memories'}.`, TITLE, { timeOut: 5000 });
    openAfterRender = to.key;
    updateUI();
    await Vec.purgeCollection(getSettings(), collectionKey(from.key)).catch(() => {});
    if (store.bookName && Lore.bookExists(store.bookName)) await indexCharacters(store.bookName, [to.key]);
}

async function dismissSame(a, b) {
    const store = getStore();
    if (!store) return;
    store.notSame = [...new Set([...(store.notSame || []), pairKey(a, b)])];
    await saveStore();
    updateUI();
}

/** Take another name off a character. Memories stay where they are; new ones under that name go to a separate character. */
async function removeAlias(name) {
    const store = getStore();
    const alias = findAlias(norm(name));
    if (!store || !alias) { updateUI(); return; }
    store.aliases = aliasList().filter(a => a !== alias);
    if (store.bookName && Lore.bookExists(store.bookName)) {
        await Lore.mutateBook(store.bookName, (d) => {
            for (const e of ourEntries(d)) if (e.memClusters.charKey === alias.to.key) setEntryKeys(e, alias.to, e.memClusters.keys || []);
        });
    }
    await saveStore();
    toastr.success(`${alias.name} is no longer another name for ${alias.to.name}. Memories stay with ${alias.to.name}.`, TITLE, { timeOut: 5000 });
    updateUI();
}

async function charListTarget(key) {
    const store = getStore();
    const data = store?.bookName && Lore.bookExists(store.bookName) ? await Lore.loadBook(store.bookName) : null;
    const row = charListRows(data).find(r => r.key === key);
    return { store, data, row };
}

/** Deletes every memory and the overview of one character, and its vectors. */
async function deleteCharMemories(store, key) {
    if (store.bookName && Lore.bookExists(store.bookName)) {
        await Lore.mutateBook(store.bookName, (d) => {
            for (const e of ourEntries(d)) if (e.memClusters.charKey === key) delete d.entries[e.uid];
            for (const e of digestEntries(d)) if (e.memClusters.charKey === key) delete d.entries[e.uid];
        });
    }
    await Vec.purgeCollection(getSettings(), collectionKey(key)).catch(() => {});
}

function countText(r) {
    return `${r.count} ${r.count === 1 ? 'memory' : 'memories'}${r.overview ? ' and the overview' : ''}`;
}

async function clearCharMemories(key) {
    const { store, row } = await charListTarget(key);
    if (!store || !row) { updateUI(); return; }
    const ctx = SillyTavern.getContext();
    const name = escapeHtml(row.name);
    const ok = await ctx.callGenericPopup(`<h3>Clear all of ${name}'s memories?</h3>
        <p>This deletes ${countText(row)} of <b>${name}</b> from this chat's lorebook.</p>
        <p>${name} stays in the list and gets new memories from messages read after this. Their storylines and dates elsewhere are kept.</p>
        <p class="mc-warning"><i class="fa-solid fa-triangle-exclamation"></i> This can't be undone. If messages that were already read are read again (after an edit, a swipe or a rebuild), memories from them may come back.</p>`,
        ctx.POPUP_TYPE.CONFIRM, '', { okButton: 'Clear all', cancelButton: 'Keep' });
    if (!ok) return;
    await deleteCharMemories(store, key);
    // A side character with no memories would drop out of the list: keep them, since they stay tracked.
    if (row.kind !== KIND.CARD && !(store.addedChars || []).some(c => c.key === key)) {
        store.addedChars = [...(store.addedChars || []), { key, name: row.name, kind: row.kind, kept: true }];
    }
    await saveStore();
    toastr.success(`Cleared ${countText(row)} of ${row.name}.`, TITLE, { timeOut: 4000 });
    updateUI();
}

async function removeCharacter(key) {
    const { store, row } = await charListTarget(key);
    if (!store || !row) { updateUI(); return; }
    const ctx = SillyTavern.getContext();
    const name = escapeHtml(row.name);
    const ok = await ctx.callGenericPopup(`<h3>Remove ${name}?</h3>
        <p>This deletes ${countText(row)} of <b>${name}</b> from this chat's lorebook, and ${name} gets no new memories in this chat, even when messages are read again. ${row.kind === KIND.CARD ? 'The card itself is not changed, and other chats are not affected.' : 'Other chats are not affected.'}</p>
        <p>To bring ${name} back, use "Add a character" with the same name. Memories deleted now don't come back by themselves.</p>
        <p class="mc-warning"><i class="fa-solid fa-triangle-exclamation"></i> This can't be undone.</p>`,
        ctx.POPUP_TYPE.CONFIRM, '', { okButton: 'Remove', cancelButton: 'Keep' });
    if (!ok) return;
    await deleteCharMemories(store, key);
    store.addedChars = (store.addedChars || []).filter(c => c.key !== key);
    store.removedChars = [...(store.removedChars || []).filter(r => r.key !== key), { key, name: row.name, kind: row.kind }];
    await saveStore();
    toastr.success(`Removed ${row.name} from this chat's memories${row.count ? ` and deleted ${countText(row)}` : ''}.`, TITLE, { timeOut: 4000 });
    updateUI();
}

async function addCharacter() {
    if (!hasChat()) { toastr.info('Open a chat first.', TITLE); return; }
    const store = getStore();
    const ctx = SillyTavern.getContext();
    const removed = removedChars();
    const input = await ctx.callGenericPopup(`<h3>Add a character</h3>
        <p>Name of a character who should get memories in this chat. They are told to the memory model with the rest of the cast, so new messages give them memories, even when side characters aren't tracked. You can also write memories for them yourself with "Add a memory".</p>
        ${removed.length ? `<p>Removed from this chat: ${removed.map(r => `<b>${escapeHtml(r.name)}</b>`).join(', ')}. Type one of these names to bring them back.</p>` : ''}`,
        ctx.POPUP_TYPE.INPUT, '', { okButton: 'Add', cancelButton: 'Cancel' });
    const name = String(input ?? '').trim().replace(/\s+/g, ' ').slice(0, 40);
    if (!name) return;
    const n = norm(name);
    if (!n || !/\p{L}/u.test(n)) { toastr.info('Give the character a name with letters in it.', TITLE); return; }

    const back = removed.find(r => norm(r.name) === n);
    if (back) {
        store.removedChars = removed.filter(r => r !== back);
        if (back.kind !== KIND.CARD) store.addedChars = [...(store.addedChars || []).filter(c => c.key !== back.key), { key: back.key, name: back.name, kind: back.kind }];
        await saveStore();
        toastr.success(`${back.name} is back and gets memories from new messages again.`, TITLE, { timeOut: 4000 });
        updateUI();
        return;
    }
    const alias = findAlias(n);
    if (alias) { toastr.info(`${alias.name} is another name for ${alias.to.name} in this chat. To make them two characters, take that name off under ${alias.to.name} first.`, TITLE, { timeOut: 7000 }); return; }
    const card = getCards().find(c => norm(c.name) === n);
    if (card?.excluded) { toastr.info(`${card.name} is set as a narrator. Tick "Save memories for ${card.name}" above to give them memories.`, TITLE, { timeOut: 6000 }); return; }
    const data = store.bookName && Lore.bookExists(store.bookName) ? await Lore.loadBook(store.bookName) : null;
    const listed = charListRows(data).find(r => norm(r.name) === n) || [...knownCast(data).values()].find(c => norm(c.name) === n);
    if (listed) { toastr.info(`${listed.name} already gets memories in this chat.`, TITLE); return; }
    const kind = n === norm(userName()) ? KIND.USER : KIND.NPC;
    const key = `${kind === KIND.USER ? 'user' : 'npc'}:${n}`;
    store.addedChars = [...(store.addedChars || []).filter(c => c.key !== key), { key, name, kind }];
    await saveStore();
    toastr.success(`Added ${name}. New messages can give ${name} memories.`, TITLE, { timeOut: 4000 });
    updateUI();
}

function renderCardToggles() {
    const box = $('#mc_card_toggles');
    if (!box.length) return;
    const cards = hasChat() ? getCards() : [];
    if (!cards.length) { box.html('<small>Open a chat to choose which cards keep memories.</small>'); return; }
    box.html(cards.map(c => `
        <label class="checkbox_label" title="Turn off for a narrator or storyteller card: it gets no memories of its own, and the side characters it plays are recalled instead.">
            <input type="checkbox" class="mc-card-toggle" data-filter="${escapeHtml(c.filter)}" ${c.excluded ? '' : 'checked'}>
            <span>Save memories for <b>${escapeHtml(c.name)}</b>${c.excluded ? ' <small>(narrator)</small>' : ''}</span>
        </label>`).join('') +
        (cards.every(c => c.excluded) && !getSettings().trackNpcs
            ? '<small class="mc-warning"><i class="fa-solid fa-triangle-exclamation"></i> No card keeps memories and side characters are off, so nothing will be saved.</small>'
            : ''));
}

async function renderStatus() {
    const status = $('#mc_status');
    const browser = $('#mc_browser');
    if (!status.length) return;
    renderCardToggles();
    // Don't redraw the list under an open edit form; it is redrawn when the form closes.
    if ((editingUid !== null && browser.find('.mc-edit-form').length) || dragging) {
        if (hasChat()) return;
        editingUid = null;
        dragging = false;
    }
    if (!hasChat()) {
        status.text('Open a chat to see its memories.');
        browser.empty();
        renderCharList(null);
        renderThreads(null);
        return;
    }
    const store = getStore();
    const plan = planWork();
    const chat = SillyTavern.getContext().chat;
    const covered = store.batches.reduce((a, b) => a + (b.end - b.start + 1), 0);
    let data = null;
    if (store.bookName && Lore.bookExists(store.bookName)) data = await Lore.loadBook(store.bookName);
    const entries = ourEntries(data);
    shareIndex = new Map();
    for (const e of entries) {
        const id = e.memClusters.share;
        if (id) shareIndex.set(id, [...(shareIndex.get(id) || []), e.memClusters.character]);
    }
    renderCharList(data);
    const groups = new Map();
    for (const e of entries) {
        if (!passesFilter(e)) continue;
        const m = e.memClusters;
        if (!groups.has(m.charKey)) groups.set(m.charKey, { key: m.charKey, name: m.character, kind: m.kind, list: [] });
        groups.get(m.charKey).list.push(e);
    }
    const threads = [...activeThreadSet()].length ? [...(store.batches || [])].sort((a, b) => b.end - a.end).slice(0, Math.max(1, Number(getSettings().threadWindow) || 1)).flatMap(b => b.activeThreads || []) : [];
    status.html(
        `Lorebook: <b>${escapeHtml(store.bookName || '(created on first update)')}</b><br>` +
        `Read: <b>${covered}</b> of ${chat.length} messages` +
        `${store.skipBefore ? ` (history before #${store.skipBefore + 1} skipped)` : ''}` +
        ` · Waiting: <b>${plan.tailTurns}</b> ${plan.tailTurns === 1 ? 'reply' : 'replies'}` +
        `${plan.ranges.some(r => r.gap) ? ', <b>changed messages</b> to re-read' : ''}<br>` +
        `Memories: <b>${entries.length}</b> across ${groups.size} ${groups.size === 1 ? 'character' : 'characters'}` +
        `${getSettings().paused ? ' · <b>Paused</b>' : ''}` +
        `${threads.length ? `<br>Active storylines: ${[...new Set(threads)].map(escapeHtml).join(', ')}` : ''}`,
    );

    // Keep open groups open and the scroll position where it was (re-rendering used to close them).
    const openKeys = new Set(browser.find('details.mc-char[open]').map((_, el) => el.dataset.key).get());
    if (openAfterRender) { openKeys.add(openAfterRender); openAfterRender = null; }
    const scroll = browser.scrollTop();

    renderThreads(data);
    renderAssignBar();
    const byDate = getSettings().browserSort === 'date';
    const order = byDate ? byDateOrder : byStoryOrder;
    const canMove = !selectMode && !threadFilter && !dateFilter && !byDate;
    const sorted = [...groups.values()].sort((a, b) => (a.kind === KIND.CARD ? -1 : 0) - (b.kind === KIND.CARD ? -1 : 0) || a.name.localeCompare(b.name));
    const empty = (threadFilter || dateFilter) && entries.length ? '<small>No memories match this filter.</small>' : '<small>No memories yet.</small>';
    if (getSettings().browserView === 'flat') {
        // Every character's memories in one list, in story order.
        const all = sorted.flatMap(g => g.list).sort(order);
        browser.html(all.length
            ? `<div class="mc-flat-head"><small>${all.length} ${all.length === 1 ? 'memory' : 'memories'} of ${sorted.length} ${sorted.length === 1 ? 'character' : 'characters'}, ${byDate ? 'by in-story date' : 'in story order. Moving one here places it among everyone\'s memories'}.</small></div>
               <ul class="mc-list mc-flat" data-key="${ALL_KEY}">${listRows(all, { canMove, showWho: true })}</ul>`
            : empty);
    } else {
        browser.html(sorted.map(g => {
            const dg = digestFor(data, g.key);
            const list = g.list.sort(order);
            return `
            <details class="mc-char" data-key="${escapeHtml(g.key)}" ${openKeys.has(g.key) ? 'open' : ''}>
                <summary><b>${escapeHtml(g.name)}</b> <small>${g.kind === KIND.CARD ? 'card' : g.kind === KIND.USER ? 'you' : 'side character'} · ${g.list.length}</small></summary>
                ${dg ? `<div class="mc-digest"><i class="fa-solid fa-book-open" title="Overview"></i> <span>${escapeHtml(digestText(dg))}${dg.memClusters.edited ? ' <i class="fa-solid fa-user-pen mc-edited" title="edited by you"></i>' : ''}</span> <i class="fa-solid fa-pen mc-edit" data-uid="${dg.uid}" title="Edit this overview"></i> <i class="fa-solid fa-trash-can mc-del" data-uid="${dg.uid}" title="Delete this overview (it will be rewritten)"></i></div>` : ''}
                <ul class="mc-list" data-key="${escapeHtml(g.key)}">${listRows(list, { canMove })}</ul>
                <div class="mc-add menu_button" data-key="${escapeHtml(g.key)}" title="Write a memory for ${escapeHtml(g.name)} yourself"><i class="fa-solid fa-plus"></i> Add a memory for ${escapeHtml(g.name)}</div>
            </details>`;
        }).join('') || empty);
    }
    browser.scrollTop(scroll);
    enableDragging(browser);
}

const ALL_KEY = '__all';
const HOW_ICONS = { experienced: 'fa-person-running', witnessed: 'fa-eye', told: 'fa-comment' };

/** One memory row. showWho: name the character (the flat list). */
function memoryLi(e, i, count, { canMove, showWho = false }) {
    const m = e.memClusters;
    const info = `${showWho ? `${m.character} · ` : ''}${m.date ? `${m.date} · ` : ''}${m.how}${m.source ? ` by ${m.source}` : ''} · importance ${m.importance || 5}${m.thread ? ` · ${m.thread}` : ''}`;
    return `
    <li data-uid="${e.uid}" class="${selectedUids.has(e.uid) ? 'mc-picked' : ''}">
        ${selectMode ? `<input type="checkbox" class="mc-pick" data-uid="${e.uid}" ${selectedUids.has(e.uid) ? 'checked' : ''} title="Select">` : ''}
        ${canMove ? `<span class="mc-move">
            <i class="fa-solid fa-grip-vertical mc-drag" title="Drag to move"></i>
            <i class="fa-solid fa-chevron-up mc-up ${i === 0 ? 'mc-off' : ''}" data-uid="${e.uid}" title="Move earlier"></i>
            <i class="fa-solid fa-chevron-down mc-down ${i === count - 1 ? 'mc-off' : ''}" data-uid="${e.uid}" title="Move later"></i>
        </span>` : ''}
        <i class="fa-solid ${HOW_ICONS[m.how] || 'fa-circle'}" title="${escapeHtml(info)}"></i>
        <span title="${escapeHtml(info)}">${showWho ? `<b class="mc-who">${escapeHtml(m.character)}</b> ` : ''}${m.date ? `<small class="mc-date${m.dateGuess ? ' mc-date-guess' : ''}" title="${m.dateGuess ? 'In-story date, written by the memory model: check it, and change it in the editor or the Dates section if it is wrong' : 'In-story date'}">${m.dateGuess ? '<i class="fa-solid fa-wand-magic-sparkles"></i> ' : ''}${escapeHtml(m.date)}</small> ` : ''}${escapeHtml(entryMemory(e))}${m.consolidated ? ' <i class="fa-solid fa-layer-group" title="merged"></i>' : ''}${(shareIndex.get(m.share)?.length || 0) > 1 ? ` <i class="fa-solid fa-people-group mc-shared" title="Shared with ${escapeHtml(shareIndex.get(m.share).filter(n => n !== m.character).join(', '))}: an edit is made to every copy"></i>` : ''}${(m.importance || 0) >= 8 ? ' <i class="fa-solid fa-star mc-important" title="important"></i>' : ''}${m.manual ? ' <i class="fa-solid fa-user-plus mc-edited" title="added by you: kept if messages are rolled back, never merged"></i>' : m.edited ? ' <i class="fa-solid fa-user-pen mc-edited" title="edited by you: kept if its messages are rolled back, never merged"></i>' : ''}</span>
        <i class="fa-solid fa-thumbtack mc-pin ${m.pinned ? 'mc-pin-on' : ''}" data-uid="${e.uid}" title="${m.pinned ? 'Always recalled: sent with every reply. Tap to stop.' : 'Tap to always recall this memory, even when recall would not pick it.'}"></i>
        <i class="fa-solid fa-pen mc-edit" data-uid="${e.uid}" title="Edit this memory"></i>
        <i class="fa-solid fa-trash-can mc-del" data-uid="${e.uid}" title="Delete this memory"></i>
    </li>`;
}

/** Drag to reorder (jQuery UI, which SillyTavern ships); the arrows do the same without dragging. */
function enableDragging(browser) {
    if (!$.fn.sortable) { browser.find('.mc-drag').hide(); return; }
    browser.find('ul.mc-list').sortable({
        handle: '.mc-drag',
        axis: 'y',
        items: '> li',
        tolerance: 'pointer',
        start: () => { dragging = true; },
        stop: () => { dragging = false; },
        update: function (_ev, ui) {
            const uid = Number(ui.item.attr('data-uid'));
            const to = ui.item.parent().children('li').index(ui.item);
            dragging = false;
            moveMemory(this.dataset.key, uid, to);
        },
    });
}

function onSettingInput(el) {
    const s = getSettings();
    const key = el.dataset.setting;
    let v;
    if (el.type === 'checkbox') v = el.checked;
    else if (el.type === 'number' || el.type === 'range' || el.dataset.type === 'number') v = Number(el.value);
    else v = el.value;
    s[key] = v;
    saveSettings();
    refreshConditionalUI();

    if (['activation', 'markVectorized', 'cardConstant', 'wiPosition', 'wiDepth', 'wiRole', 'wiOrder'].includes(key)) {
        clearTimeout(onSettingInput.applyTimer);
        onSettingInput.applyTimer = setTimeout(() => applyActivationSettings().then(() => {
            if (key === 'activation' && v === ACTIVATION.VECTOR) reindexAll();
        }), 600);
    }
    if (['enabled', 'paused', 'holdBackTurns', 'maxTurnsPerBatch', 'includeHidden'].includes(key)) updateUI();
    if (key === 'browserView' || key === 'browserSort') { if (editingUid !== null) closeEditor(); renderStatus(); }
    if (key === 'enabled' && !v) clearInjection();
    if (key === 'useChatSlot') {
        const name = getStore()?.bookName;
        if (name && Lore.bookExists(name)) placeBook(name).then(() => updateUI());
    }
    if (key === 'hideBooks' || (key === 'bookPrefix' && getSettings().hideBooks)) {
        clearTimeout(onSettingInput.hideTimer);
        onSettingInput.hideTimer = setTimeout(applyHideBooks, 400);
    }
}

function bindUI() {
    $(document).on('input change', '#mc_settings [data-setting]', function () { onSettingInput(this); });

    $('#mc_run').on('click', () => runUpdate({ force: true }));
    $('#mc_stop').on('click', stopUpdate);
    $('#mc_open_book').on('click', () => {
        const store = getStore();
        if (!store?.bookName || !Lore.openInEditor(store.bookName)) toastr.info('No lorebook for this chat yet.', TITLE);
    });
    $('#mc_rebuild').on('click', rebuildChat);
    $('#mc_reindex').on('click', reindexAll);
    $('#mc_preview').on('click', previewRecall);
    $('#mc_test_llm').on('click', testLLM);
    $('#mc_test_vec').on('click', async () => {
        setConnStatus('loading', 'Testing embeddings…');
        const r = await Vec.testEmbeddings(getSettings());
        setConnStatus(r.success ? 'success' : 'error', r.message);
    });
    $('#mc_clear_vec_cache').on('click', async () => {
        await Vec.clearLocalCache();
        toastr.success('Cleared the browser embedding cache.', TITLE);
    });
    $('#mc_ollama_fetch').on('click', async () => {
        const s = getSettings();
        try {
            const models = await fetchOllamaModels(s.ollamaUrl);
            const sel = $('#mc_ollama_model').empty().append('<option value="">-- select --</option>');
            for (const m of models) sel.append(`<option value="${escapeHtml(m.name)}">${escapeHtml(m.name)}</option>`);
            sel.val(s.ollamaModel);
            toastr.success(`Found ${models.length} models.`, TITLE);
        } catch (e) {
            toastr.error(e.message, TITLE);
        }
    });
    $('#mc_profile_refresh').on('click', () => {
        const sel = document.getElementById('mc_profile');
        populateProfileDropdown(sel, getSettings().connectionProfileId);
    });
    $(document).on('click', '#mc_browser .mc-pin', function (ev) {
        ev.preventDefault();
        ev.stopPropagation();
        togglePin(Number(this.dataset.uid));
    });
    $(document).on('click', '#mc_browser .mc-del', function (ev) {
        ev.preventDefault();
        ev.stopPropagation();
        deleteMemory(Number(this.dataset.uid));
    });
    $(document).on('click', '#mc_browser .mc-up, #mc_browser .mc-down', function (ev) {
        ev.preventDefault();
        ev.stopPropagation();
        if (this.classList.contains('mc-off')) return;
        const li = $(this).closest('li');
        const ul = li.parent();
        const idx = ul.children('li').index(li);
        moveMemory(ul.attr('data-key'), Number(this.dataset.uid), idx + (this.classList.contains('mc-up') ? -1 : 1));
    });
    $(document).on('click', '#mc_browser .mc-add', function (ev) {
        ev.preventDefault();
        ev.stopPropagation();
        openAdd(this.dataset.key, this);
    });
    $('#mc_add').on('click', () => openAdd(null, null));
    $('#mc_export').on('click', () => exportMemories());
    $('#mc_import').on('click', () => importMemories());

    // Storylines
    $('#mc_regroup').on('click', () => regroupStorylines());
    $('#mc_rebuild_threads').on('click', () => regroupStorylines({ fromScratch: true }));
    $('#mc_reset_threads').on('click', () => resetStorylines());
    $('#mc_thread_add').on('click', () => openAddThread());
    $(document).on('change', '#mc_regroup_added', function () { regroupKeepAdded = this.checked; });
    $(document).on('click', '#mc_threads .mc-thread-edit', function (ev) { ev.preventDefault(); openEditThread(this.dataset.key, this); });
    $(document).on('click', '#mc_threads .mc-thread-remove', function (ev) { ev.preventDefault(); removeStoryline(this.dataset.key); });
    $(document).on('change', '#mc_regroup_keep', function () { regroupKeepManual = this.checked; });
    $(document).on('click', '#mc_threads .mc-thread-sum', function (ev) { ev.preventDefault(); summarizeThread(this.dataset.key); });
    $(document).on('click', '#mc_threads .mc-thread-rename', function (ev) { ev.preventDefault(); renameThread(this.dataset.key); });
    $(document).on('click', '#mc_threads .mc-thread-copy', async function (ev) {
        ev.preventDefault();
        const sum = getStore()?.threadSummaries?.[this.dataset.key];
        if (!sum) return;
        try { await navigator.clipboard.writeText(sum.text); toastr.success('Summary copied.', TITLE, { timeOut: 2000 }); }
        catch { toastr.warning('Could not copy; select the text instead.', TITLE); }
    });
    $(document).on('click', '#mc_threads .mc-thread-show', function (ev) {
        ev.preventDefault();
        threadFilter = this.dataset.key;
        const sec = $('#mc_browser').closest('details')[0];
        if (sec) sec.open = true;
        renderStatus().then(() => {
            $('#mc_browser details.mc-char').each((_, d) => { d.open = true; });
            $('#mc_thread_filter')[0]?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
        });
    });
    $('#mc_thread_filter').on('change', function () {
        threadFilter = this.value;
        renderStatus().then(() => { if (threadFilter) $('#mc_browser details.mc-char').each((_, d) => { d.open = true; }); });
    });
    $('#mc_select_toggle').on('click', () => {
        if (editingUid !== null) { closeEditor(); }
        selectMode = !selectMode;
        rangeMode = false;
        rangeAnchor = null;
        if (!selectMode) selectedUids.clear();
        renderStatus();
    });
    // Ticking: one at a time; Shift+tick (or "Select range" then two taps) covers everything in between,
    // in the order shown. Only memories you can see are included (not those in collapsed groups).
    $(document).on('click', '#mc_browser .mc-pick', function (ev) {
        const uid = Number(this.dataset.uid);
        const boxes = $('#mc_browser .mc-pick').filter(':visible').get();
        const from = rangeAnchor === null ? -1 : boxes.findIndex(b => Number(b.dataset.uid) === rangeAnchor);
        const to = boxes.indexOf(this);
        if ((ev.shiftKey || rangeMode) && from >= 0 && to >= 0 && from !== to) {
            const on = rangeMode ? true : this.checked;
            const [lo, hi] = from < to ? [from, to] : [to, from];
            for (let i = lo; i <= hi; i++) setPicked(boxes[i], on);
            if (rangeMode) {
                rangeMode = false;
                toastr.success(`Selected ${hi - lo + 1} memories.`, TITLE, { timeOut: 2000 });
            }
        } else {
            setPicked(this, rangeMode ? true : this.checked);
        }
        rangeAnchor = uid;
        renderAssignBar();
    });
    $('#mc_select_range').on('click', () => {
        rangeMode = !rangeMode;
        rangeAnchor = null;
        renderAssignBar();
    });
    $('#mc_select_all').on('click', () => {
        $('#mc_browser .mc-pick').each((_, el) => { el.checked = true; selectedUids.add(Number(el.dataset.uid)); $(el).closest('li').addClass('mc-picked'); });
        renderAssignBar();
    });
    $('#mc_select_none').on('click', () => {
        selectedUids.clear();
        rangeAnchor = null;
        rangeMode = false;
        $('#mc_browser .mc-pick').prop('checked', false).closest('li').removeClass('mc-picked');
        renderAssignBar();
    });
    const doAssign = async (clear) => {
        if (!selectedUids.size) { toastr.info('Select some memories first.', TITLE); return; }
        const name = clear ? '' : String($('#mc_assign_name').val() || '').trim();
        if (!clear && !name) { toastr.info('Type or pick a storyline name.', TITLE); $('#mc_assign_name').trigger('focus'); return; }
        const r = await assignThread([...selectedUids], name);
        if (!r?.n) return;
        toastr.success(clear ? `Removed the storyline from ${r.n} ${r.n === 1 ? 'memory' : 'memories'}.` : `Put ${r.n} ${r.n === 1 ? 'memory' : 'memories'} in "${r.name}".`, TITLE, { timeOut: 3000 });
        selectedUids.clear();
        $('#mc_assign_name').val('');
        updateUI();
    };
    const doDate = async (clear) => {
        if (!selectedUids.size) { toastr.info('Select some memories first.', TITLE); return; }
        const date = clear ? '' : readDatePick($('#mc_date_pick').closest('.mc-date-pick'));
        if (!clear && !date) { toastr.info('Pick an in-story date, or choose "New date…" and type one.', TITLE); ($('#mc_date_pick').val() === NEW_DATE ? $('#mc_date_value') : $('#mc_date_pick')).trigger('focus'); return; }
        const n = await assignDate([...selectedUids], date);
        if (!n) return;
        toastr.success(clear ? `Removed the in-story date from ${n} ${n === 1 ? 'memory' : 'memories'}.` : `Dated ${n} ${n === 1 ? 'memory' : 'memories'} "${date}".`, TITLE, { timeOut: 3000 });
        selectedUids.clear();
        $('#mc_date_value').val('').hide();
        $('#mc_date_pick').val('');
        updateUI();
    };
    $('#mc_date_go').on('click', () => doDate(false));
    $(document).on('change', '#mc_settings .mc-date-sel', function () {
        const input = $(this).siblings('.mc-date-new');
        const isNew = this.value === NEW_DATE;
        input.toggle(isNew);
        if (isNew) input.trigger('focus');
    });
    $('#mc_date_filter').on('change', function () { dateFilter = this.value; selectedUids.clear(); renderStatus(); });
    $(document).on('click', '#mc_dates .mc-date-up, #mc_dates .mc-date-down', function () {
        if ($(this).hasClass('mc-off')) return;
        moveDate($(this).closest('.mc-date-row').attr('data-date'), $(this).hasClass('mc-date-up') ? -1 : 1);
    });
    $(document).on('click', '#mc_dates .mc-date-rename', function () { const row = $(this).closest('.mc-date-row'); openRenameDate(row.attr('data-date'), row[0]); });
    $(document).on('click', '#mc_dates .mc-date-del', function () { clearDateEverywhere($(this).closest('.mc-date-row').attr('data-date')); });
    $(document).on('click', '#mc_dates .mc-date-show', function () {
        dateFilter = $(this).closest('.mc-date-row').attr('data-date');
        renderStatus();
        const list = document.querySelector('#mc_browser');
        list?.closest('details')?.setAttribute('open', '');
        list?.scrollIntoView({ block: 'nearest' });
    });
    $('#mc_dates_story').on('click', () => setDateOrder('story'));
    $('#mc_dates_number').on('click', () => setDateOrder('number'));
    $('#mc_date_clear').on('click', () => doDate(true));
    $('#mc_date_value').on('keydown', (ev) => { if (ev.key === 'Enter') { ev.preventDefault(); doDate(false); } });
    $('#mc_assign_go').on('click', () => doAssign(false));
    $('#mc_assign_clear').on('click', () => doAssign(true));
    $('#mc_assign_name').on('keydown', (ev) => { if (ev.key === 'Enter') { ev.preventDefault(); doAssign(false); } });
    $(document).on('click', '#mc_browser .mc-edit', function (ev) {
        ev.preventDefault();
        ev.stopPropagation();
        openEditor(Number(this.dataset.uid), this);
    });
    $(document).on('click', '#mc_browser .mc-edit-save', function (ev) {
        ev.preventDefault();
        ev.stopPropagation();
        saveEdit($(this).closest('.mc-edit-form')[0]);
    });
    $(document).on('click', '#mc_browser .mc-edit-cancel', function (ev) {
        ev.preventDefault();
        ev.stopPropagation();
        closeEditor();
        updateUI();
    });

    $(document).on('click', '#mc_char_list .mc-cm-clear', function () { clearCharMemories(this.closest('.mc-cm').dataset.key); });
    $(document).on('click', '#mc_char_list .mc-cm-same', function () { askCombine(this.closest('.mc-cm').dataset.key); });
    $(document).on('click', '#mc_char_list .mc-cm-hint-yes', function () { const h = this.closest('.mc-cm-hint').dataset; askCombine(h.a, h.b); });
    $(document).on('click', '#mc_char_list .mc-cm-hint-no', function () { const h = this.closest('.mc-cm-hint').dataset; dismissSame(h.a, h.b); });
    $(document).on('click', '#mc_char_list .mc-cm-alias-del', function () { removeAlias(this.dataset.name); });
    $(document).on('click', '#mc_char_list .mc-cm-remove', function () { removeCharacter(this.closest('.mc-cm').dataset.key); });
    $(document).on('click', '#mc_add_char', () => addCharacter());
    $(document).on('change', '#mc_card_toggles .mc-card-toggle', function () {
        const s = getSettings();
        const f = this.dataset.filter;
        s.excludedCards = s.excludedCards.filter(x => x !== f);
        if (!this.checked) s.excludedCards.push(f);
        saveSettings();
        updateUI();
    });
    $(document).on('click', '.mc-reset-prompt', function () {
        const key = this.dataset.target;
        getSettings()[key] = defaultSettings[key];
        saveSettings();
        loadSettingsIntoUI();
    });
}

// ─── Slash commands ──────────────────────────────────────────────────

function registerSlashCommands() {
    try {
        const { SlashCommandParser, SlashCommand } = SillyTavern.getContext();
        if (!SlashCommandParser || !SlashCommand) return;
        SlashCommandParser.addCommandObject(SlashCommand.fromProps({
            name: 'memories-update',
            callback: async () => { await runUpdate({ force: true }); return ''; },
            helpString: 'Memory Clusters: read any unread messages for character memories now.',
        }));
        SlashCommandParser.addCommandObject(SlashCommand.fromProps({
            name: 'memories-recall',
            callback: async () => {
                const ctx = SillyTavern.getContext();
                const speaker = currentSpeakerCard() || getCards()[0];
                return getSettings().activation !== ACTIVATION.KEYWORD && speaker ? await buildRecallBlock(ctx.chat, speaker) : '';
            },
            helpString: 'Memory Clusters: return the memories that would be recalled for the current character right now (vector and smart modes).',
        }));
        SlashCommandParser.addCommandObject(SlashCommand.fromProps({
            name: 'memories-pause',
            callback: async () => {
                const s = getSettings();
                s.paused = !s.paused;
                saveSettings();
                loadSettingsIntoUI();
                updateUI();
                return s.paused ? 'paused' : 'running';
            },
            helpString: 'Memory Clusters: pause or resume automatic memory updates.',
        }));
    } catch (e) {
        console.warn(LOG, 'Slash commands not registered:', e);
    }
}

// ─── Events ──────────────────────────────────────────────────────────

let verifyTimer = null;
function scheduleVerify() {
    clearTimeout(verifyTimer);
    verifyTimer = setTimeout(async () => {
        if (!hasChat() || !getSettings().enabled) return;
        if (running) { rerunWanted = true; return; }
        try {
            const undone = await verifyHistory();
            if (undone) scheduleUpdate();
        } catch (e) {
            console.warn(LOG, 'Verify failed:', e);
            notify('error', `Could not update memories after the message change: ${e.message}`);
        }
        updateUI();
    }, TUNING.verifyDelay);
}

function onMessageReceived(idx) {
    if (!getSettings().enabled) return;
    const m = SillyTavern.getContext().chat?.[idx];
    if (m && !m.is_user) scheduleUpdate();
    updateUI();
}

async function onChatChanged() {
    clearTimeout(updateTimer);
    selectedUids.clear();
    selectMode = false;
    dateFilter = '';
    threadFilter = '';
    rangeMode = false;
    rangeAnchor = null;
    stopUpdate();
    draftedChId = null;
    clearInjection();
    setTimeout(async () => {
        if (!hasChat()) { updateUI(); return; }
        try {
            await forkIfCopied();
            await verifyHistory();
            // Older chats had the memory lorebook in the chat slot: free it.
            const name = SillyTavern.getContext().chatMetadata?.[MODULE]?.bookName;
            if (name && !usesChatSlot() && Lore.bookExists(name)) await placeBook(name);
        } catch (e) {
            console.warn(LOG, 'Chat check failed:', e);
        }
        updateUI();
        if (getSettings().hideBooks) applyHideBooks();
        if (getSettings().enabled && !getSettings().paused) scheduleUpdate();
    }, 300);
}

// ─── Hiding memory lorebooks from SillyTavern's menus ────────────────
/*
 * Every chat gets its own memory lorebook, so SillyTavern's lorebook lists fill up
 * with them. With "hideBooks" on, they are taken out of those lists whenever
 * SillyTavern draws them. The lorebooks themselves are not touched and keep working.
 * Never hidden: the open chat's own lorebook, and any lorebook that is chosen in
 * that list (in use as a global, chat, character or persona lorebook).
 */
const BOOK_LISTS = [
    '#world_editor_select',                 // World Info editor: which lorebook to edit
    '#world_info',                          // always-on (global) lorebooks
    '.chat_world_info_selector',            // chat lorebook picker
    '.character_world_info_selector',       // character lorebook picker
    '.character_extra_world_info_selector', // character's extra lorebooks
    '.persona_world_info_selector',         // persona lorebook picker
    '#move_entry_target_select',            // "move entry to another lorebook"
].join(', ');
/** Options taken out of short-lived lists (pickers in popups), to put back if the toggle is turned off. */
const hiddenOptions = new Map();
let bookListObserver = null;
let pruneQueued = false;

function rememberOwnBook(name) {
    const s = getSettings();
    if (!name || s.ownBooks.includes(name)) return;
    s.ownBooks.push(name);
    if (s.ownBooks.length > 5000) s.ownBooks.splice(0, s.ownBooks.length - 5000);
    saveSettings();
}

/** A per-chat lorebook this extension made: one it recorded, or one named with the per-chat prefix. */
function isOwnBook(name) {
    const s = getSettings();
    if (s.ownBooks.includes(name)) return true;
    const prefix = String(s.bookPrefix || '');
    return prefix.trim().length >= 3 && name.startsWith(prefix) && name.length > prefix.length
        && !(s.bookMode === 'fixed' && name === sanitizeBookName(s.fixedBookName || defaultSettings.fixedBookName));
}

/** Lorebooks in use right now, which stay in every list: this chat's, always-on ones, the character's and the persona's. */
function booksInUse() {
    const ctx = SillyTavern.getContext();
    const names = new Set([getStore()?.bookName, Lore.chatBoundBook()]);
    document.querySelectorAll('#world_info option:checked').forEach(o => names.add(o.textContent.trim()));
    try {
        const c = ctx.characters?.[ctx.characterId];
        names.add(c?.data?.extensions?.world);
        names.add(ctx.powerUserSettings?.persona_description_lorebook);
    } catch { /* older SillyTavern */ }
    names.delete(undefined); names.delete(null); names.delete('');
    return names;
}

function pruneBookList(select, keep = booksInUse()) {
    const removed = [];
    for (const o of [...select.options]) {
        const name = o.textContent.trim();
        if (!name || o.selected || keep.has(name) || !o.value || !isOwnBook(name)) continue;
        removed.push({ opt: o, index: o.index });
        o.remove();
    }
    if (!removed.length) return;
    // The two lists on the World Info page are rebuilt by SillyTavern itself; popups' are not.
    if (!select.matches('#world_editor_select, #world_info')) {
        hiddenOptions.set(select, [...(hiddenOptions.get(select) || []), ...removed]);
    }
    if ($(select).data('select2')) $(select).trigger('change.select2');
}

function pruneBookLists() {
    pruneQueued = false;
    if (!getSettings().hideBooks) return;
    const keep = booksInUse();
    document.querySelectorAll(BOOK_LISTS).forEach(sel => pruneBookList(sel, keep));
}

function queuePrune() {
    if (pruneQueued) return;
    pruneQueued = true;
    queueMicrotask(pruneBookLists);
}

function watchBookLists() {
    if (bookListObserver) return;
    bookListObserver = new MutationObserver((mutations) => {
        for (const m of mutations) {
            for (const n of m.addedNodes) {
                if (n.nodeType !== 1) continue;
                if (n.matches(BOOK_LISTS) || (n.tagName === 'OPTION' && n.parentElement?.matches(BOOK_LISTS)) || n.querySelector(BOOK_LISTS)) { queuePrune(); return; }
            }
        }
    });
    bookListObserver.observe(document.body, { childList: true, subtree: true });
}

/** Put every hidden lorebook back, for example when the toggle is turned off or the chat changes. */
async function restoreBookLists() {
    for (const [select, list] of hiddenOptions) {
        if (!select.isConnected) continue;
        const have = new Set([...select.options].map(o => o.textContent.trim()));
        for (const { opt, index } of list.sort((a, b) => a.index - b.index)) {
            if (have.has(opt.textContent.trim())) continue;
            select.add(opt, select.options[index] || null);
        }
        if ($(select).data('select2')) $(select).trigger('change.select2');
    }
    hiddenOptions.clear();
    try {
        await SillyTavern.getContext().updateWorldInfoList?.();
        $('#world_info').trigger('change.select2');
    } catch (e) {
        console.warn(LOG, 'Could not redraw the lorebook lists:', e);
    }
}

async function applyHideBooks() {
    if (getSettings().hideBooks) {
        watchBookLists();
        await restoreBookLists();   // the open chat's lorebook may have been hidden while another chat was open
        pruneBookLists();
    } else {
        bookListObserver?.disconnect();
        bookListObserver = null;
        await restoreBookLists();
    }
}

// ─── Testing branch tag ──────────────────────────────────────────────
/*
 * New things land on the "testing" branch first. When this copy was installed from
 * that branch (by hand, or with the Starkit Hangar's alien switch), the settings
 * header says so. On main nothing is shown, so this code can be merged as it is.
 */
function extensionFolder() {
    try {
        const parts = new URL(import.meta.url).pathname.split('/');
        return decodeURIComponent(parts[parts.length - 2] || '');
    } catch { return ''; }
}

async function installedBranch() {
    const folder = extensionFolder();
    if (!folder) return '';
    const headers = SillyTavern.getContext().getRequestHeaders();
    for (const global of [false, true]) {
        try {
            const r = await fetch('/api/extensions/version', { method: 'POST', headers, body: JSON.stringify({ extensionName: folder, global }) });
            if (!r.ok) continue;
            const data = await r.json();
            return String(data?.currentBranchName || '');
        } catch { /* try the other place */ }
    }
    return '';
}

async function showBranchTag() {
    const branch = await installedBranch();
    if (!/(^|\/)testing$/.test(branch)) return;
    const title = $('#mc_settings > .inline-drawer > .inline-drawer-header > b').first();
    if (!title.length || title.next('.mc-branch-tag').length) return;
    title.after('<span class="mc-branch-tag" title="Installed from the testing branch. New things land here first, so it can break and updates often. Install from main for the stable version.">Testing</span>');
}

// ─── Starkit look ────────────────────────────────────────────────────
/*
 * Three looks, shared by every Starkit extension: Space Age (the default), Cosmic Arcade,
 * and Classic, which follows your SillyTavern theme and is how this panel always looked.
 * Memory Clusters draws only its settings panel, so it has one choice of its own:
 *   panelStyle  its settings panel
 * It is saved in extensionSettings.starkit.ships.smc. The Starkit Hangar's choice is saved
 * at the top of extensionSettings.starkit and sets every Starkit extension at once: it clears
 * each extension's own choice, and a choice left unset here follows the Hangar.
 * Cosmic Arcade is built on Space Age: both put the Space Age class on <body>, and Arcade
 * adds its own class, which recolours and reshapes the Space Age rules.
 * Every copy of the controls listens for "starkit:look" to stay in step.
 */
const STARKIT_ID = 'smc';
const STARKIT_LOOKS = [
    { key: 'panelStyle', cls: 'smc-space-age-panels', arcade: 'smc-arcade-panels', label: 'Settings panel', hint: 'These settings, the memory list and storylines' },
];
const STARKIT_THEMES = [
    { value: 'space-age', name: 'Space Age', note: "Retro '72 sunset stripes" },
    { value: 'arcade', name: 'Cosmic Arcade', note: 'Neon, pixel type and scanlines' },
    { value: 'classic', name: 'Classic', note: 'Follows your SillyTavern theme' },
];

function normalizeStarkitLook(value) {
    return value === 'classic' || value === 'arcade' ? value : 'space-age';
}

function getStarkitLook(key) {
    const all = SillyTavern.getContext().extensionSettings?.starkit ?? {};
    const own = all.ships?.[STARKIT_ID] ?? {};
    // Before there were two switches, "style" set both; the panels follow it until set on their own.
    const value = own[key] ?? (key === 'panelStyle' ? (all.panelStyle ?? all.style) : all.style);
    return normalizeStarkitLook(value);
}

function applyStarkitStyle() {
    try {
        for (const look of STARKIT_LOOKS) {
            const value = getStarkitLook(look.key);
            document.body.classList.toggle(look.cls, value !== 'classic');
            document.body.classList.toggle(look.arcade, value === 'arcade');
        }
    } catch { /* keep the current look */ }
}

// The Hangar, or this extension's own controls, changed a look.
document.addEventListener('starkit:look', applyStarkitStyle);

function setStarkitLook(key, value) {
    const c = SillyTavern.getContext();
    const isObject = v => v && typeof v === 'object';
    if (!isObject(c.extensionSettings.starkit)) c.extensionSettings.starkit = {};
    const all = c.extensionSettings.starkit;
    if (!isObject(all.ships)) all.ships = {};
    if (!isObject(all.ships[STARKIT_ID])) all.ships[STARKIT_ID] = {};
    all.ships[STARKIT_ID][key] = normalizeStarkitLook(value);
    c.saveSettingsDebounced();
    document.dispatchEvent(new CustomEvent('starkit:look'));
}

/** Three colour dots that preview a look. */
function starkitSwatch(value) {
    return `<span class="starkit-sw starkit-sw-${value}" aria-hidden="true"><i></i><i></i><i></i></span>`;
}

/** The Look dropdown, ready to drop into the settings drawer. */
function buildStarkitLookControls() {
    const box = document.createElement('div');
    box.className = 'starkit-look';
    let openKey = null;
    const paint = () => {
        box.innerHTML = '<div class="starkit-look-title">Look <small>this extension only</small></div>' + STARKIT_LOOKS.map(look => {
            const current = getStarkitLook(look.key);
            const theme = STARKIT_THEMES.find(t => t.value === current);
            const open = openKey === look.key;
            const options = STARKIT_THEMES.map(t => `
                <button type="button" role="option" class="starkit-dd-opt${t.value === current ? ' is-on' : ''}" data-key="${look.key}" data-value="${t.value}" aria-selected="${t.value === current}">
                    ${starkitSwatch(t.value)}<span class="starkit-dd-text"><b>${t.name}</b><small>${t.note}</small></span><i class="fa-solid fa-check starkit-dd-check" aria-hidden="true"></i>
                </button>`).join('');
            return `<div class="starkit-look-row">
                <div class="starkit-look-text"><span>${look.label}</span><small>${look.hint}</small></div>
                <div class="starkit-dd${open ? ' is-open' : ''}">
                    <button type="button" class="starkit-dd-btn" data-toggle="${look.key}" aria-haspopup="listbox" aria-expanded="${open}" aria-label="${look.label}: ${theme.name}">
                        ${starkitSwatch(current)}<span class="starkit-dd-name">${theme.name}</span><i class="fa-solid fa-chevron-down starkit-dd-chev" aria-hidden="true"></i>
                    </button>
                    <div class="starkit-dd-menu" role="listbox" aria-label="${look.label}"${open ? '' : ' hidden'}>${options}</div>
                </div>
            </div>`;
        }).join('');
    };
    box.addEventListener('click', event => {
        const toggle = event.target.closest('.starkit-dd-btn');
        if (toggle) {
            openKey = openKey === toggle.dataset.toggle ? null : toggle.dataset.toggle;
            paint();
            box.querySelector('.starkit-dd.is-open .starkit-dd-opt.is-on')?.focus();
            return;
        }
        const option = event.target.closest('.starkit-dd-opt');
        if (option) {
            openKey = null;
            setStarkitLook(option.dataset.key, option.dataset.value);
            box.querySelector(`.starkit-dd-btn[data-toggle="${option.dataset.key}"]`)?.focus();
        }
    });
    box.addEventListener('keydown', event => {
        if (event.key === 'Escape' && openKey) {
            // Close the menu, not SillyTavern's drawer.
            event.stopPropagation();
            const key = openKey;
            openKey = null;
            paint();
            box.querySelector(`.starkit-dd-btn[data-toggle="${key}"]`)?.focus();
        }
    });
    document.addEventListener('pointerdown', event => {
        if (openKey && !box.contains(event.target)) {
            openKey = null;
            paint();
        }
    });
    document.addEventListener('starkit:look', paint);
    paint();
    return box;
}

// ─── Init ────────────────────────────────────────────────────────────

(async function init() {
    const ctx = SillyTavern.getContext();
    const { eventSource, event_types } = ctx;
    getSettings();
    applyStarkitStyle();
    loadReasoningTemplates();

    try {
        const html = await (await fetch(new URL('./settings.html', import.meta.url))).text();
        $('#extensions_settings2').append(html);
        $('#mc_settings > .inline-drawer > .inline-drawer-content').append(buildStarkitLookControls());
        bindUI();
        loadSettingsIntoUI();
        updateButtons();
        showBranchTag();
    } catch (e) {
        console.error(LOG, 'Could not load settings panel:', e);
    }

    eventSource.on(event_types.MESSAGE_RECEIVED, onMessageReceived);
    eventSource.on(event_types.CHAT_CHANGED, onChatChanged);
    for (const ev of [event_types.MESSAGE_DELETED, event_types.MESSAGE_EDITED, event_types.MESSAGE_SWIPED, event_types.MESSAGE_UPDATED]) {
        if (ev) eventSource.on(ev, scheduleVerify);
    }
    if (event_types.GROUP_MEMBER_DRAFTED) eventSource.on(event_types.GROUP_MEMBER_DRAFTED, (chId) => { draftedChId = Number(chId); });
    if (event_types.GENERATION_ENDED) eventSource.on(event_types.GENERATION_ENDED, () => { draftedChId = null; });
    if (event_types.WORLDINFO_ENTRIES_LOADED) eventSource.on(event_types.WORLDINFO_ENTRIES_LOADED, addMemoryLore);
    if (event_types.WORLDINFO_UPDATED) eventSource.on(event_types.WORLDINFO_UPDATED, (name) => { if (name === getStore()?.bookName) updateUI(); });

    registerSlashCommands();
    eventSource.on(event_types.APP_READY, () => {
        updateUI();
        if (getSettings().hideBooks) applyHideBooks();
        console.log(LOG, `v${VERSION} loaded`);
    });
})();
