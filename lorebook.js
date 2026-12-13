/**
 * Memory Clusters — Lorebook helpers
 *
 * Thin wrappers over SillyTavern's World Info functions. Every entry this
 * extension writes carries a `memClusters` tag ({ id, character }) so it is
 * never confused with an entry the user made, even if a uid gets reused.
 *
 * AGPL-3.0
 */

const LOG = '[MemoryClusters][Lorebook]';
const CHAT_LORE_KEY = 'world_info';   // world-info.js METADATA_KEY

let wiTemplate = null;

/** ST's own blank-entry template, so new fields added by ST get their defaults. */
async function getTemplate() {
    if (wiTemplate) return wiTemplate;
    for (const path of ['/scripts/world-info.js', new URL('../../../world-info.js', import.meta.url).href]) {
        try {
            const mod = await import(path);
            if (mod?.newWorldInfoEntryTemplate) {
                wiTemplate = structuredClone(mod.newWorldInfoEntryTemplate);
                return wiTemplate;
            }
        } catch { /* try next */ }
    }
    console.warn(LOG, 'World Info template not found, using built-in defaults.');
    wiTemplate = {
        key: [], keysecondary: [], comment: '', content: '', constant: false, vectorized: false,
        selective: true, selectiveLogic: 0, addMemo: false, order: 100, position: 0, disable: false,
        ignoreBudget: false, excludeRecursion: false, preventRecursion: false,
        matchPersonaDescription: false, matchCharacterDescription: false, matchCharacterPersonality: false,
        matchCharacterDepthPrompt: false, matchScenario: false, matchCreatorNotes: false,
        delayUntilRecursion: 0, probability: 100, useProbability: true, depth: 4, outletName: '',
        group: '', groupOverride: false, groupWeight: 100, scanDepth: null, caseSensitive: null,
        matchWholeWords: null, useGroupScoring: null, automationId: '', role: 0, sticky: null,
        cooldown: null, delay: null, triggers: [],
    };
    return wiTemplate;
}

export function bookNames() {
    const ctx = SillyTavern.getContext();
    try { return ctx.getWorldInfoNames?.() || []; } catch { return []; }
}

export function bookExists(name) {
    return bookNames().includes(name);
}

export async function ensureBook(name) {
    if (bookExists(name)) return;
    const ctx = SillyTavern.getContext();
    await ctx.saveWorldInfo(name, { entries: {} }, true);
    await ctx.updateWorldInfoList();
}

export async function loadBook(name) {
    const data = await SillyTavern.getContext().loadWorldInfo(name);
    if (!data) return null;
    if (!data.entries || typeof data.entries !== 'object') data.entries = {};
    return data;
}

const writeQueues = new Map();

/**
 * Load a book, let fn change it, save it immediately.
 * fn may be async; its return value is passed through.
 *
 * SillyTavern's World Info cache returns a fresh copy on every read, so two
 * overlapping read-change-save cycles would overwrite each other's changes.
 * Writes to the same book are therefore queued and run one at a time.
 * fn must not call mutateBook itself.
 */
export function mutateBook(name, fn) {
    const run = (writeQueues.get(name) || Promise.resolve()).then(() => mutateNow(name, fn));
    writeQueues.set(name, run.catch(() => {}));
    return run;
}

async function mutateNow(name, fn) {
    const ctx = SillyTavern.getContext();
    const data = (await loadBook(name)) || { entries: {} };
    const result = await fn(data);
    await ctx.saveWorldInfo(name, data, true);
    try { ctx.reloadWorldInfoEditor?.(name); } catch { /* editor not open */ }
    return result;
}

/** Next uid, always above every existing one, so a deleted uid is never reused. */
function nextUid(data) {
    let max = -1;
    for (const k of Object.keys(data.entries)) {
        const n = Number(k);
        if (Number.isInteger(n) && n > max) max = n;
    }
    return max + 1;
}

/** Add an entry to book data with the given fields. Returns the entry. */
export async function addEntry(data, fields) {
    const tpl = await getTemplate();
    const uid = nextUid(data);
    const entry = { uid, ...structuredClone(tpl), ...fields, displayIndex: uid };
    data.entries[uid] = entry;
    return entry;
}

/** True if the entry exists and is the one this extension wrote with that id. */
export function isOurs(entry, id) {
    return !!entry && entry.memClusters && (id === undefined || entry.memClusters.id === id);
}

export function chatBoundBook() {
    return SillyTavern.getContext().chatMetadata?.[CHAT_LORE_KEY] || '';
}

export async function bindToChat(name) {
    const ctx = SillyTavern.getContext();
    if (ctx.chatMetadata[CHAT_LORE_KEY] === name) return;
    ctx.chatMetadata[CHAT_LORE_KEY] = name;
    await ctx.saveMetadata();
    $('.chat_lorebook_button').addClass('world_set');
}

export async function unbindFromChat(name) {
    const ctx = SillyTavern.getContext();
    if (ctx.chatMetadata[CHAT_LORE_KEY] !== name) return;
    delete ctx.chatMetadata[CHAT_LORE_KEY];
    await ctx.saveMetadata();
    $('.chat_lorebook_button').removeClass('world_set');
}

/** Copy a whole book to a new name (used when a chat is branched). */
export async function copyBook(from, to) {
    const src = await loadBook(from);
    const ctx = SillyTavern.getContext();
    await ctx.saveWorldInfo(to, structuredClone(src || { entries: {} }), true);
    await ctx.updateWorldInfoList();
}

/** Open the World Info panel on this book. */
export function openInEditor(name) {
    const idx = bookNames().indexOf(name);
    if (idx === -1) return false;
    const drawer = $('#WI-SP-button .drawer-toggle, #WIDrawerIcon').first();
    const content = $('#WorldInfo');
    if (content.length && !content.hasClass('openDrawer')) drawer.trigger('click');
    $('#world_editor_select').val(idx).trigger('change');
    return true;
}
