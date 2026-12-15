/**
 * Memory Clusters — Smart recall (no embeddings)
 *
 * Ranks a character's memories against the recent chat using only text and
 * the extra data the memory model writes with each memory:
 *
 *   relevance   BM25 over the memory, its keywords (with synonyms), entity
 *               names and aliases, and its story thread
 *   entities    people, places and things from the memory that appear in the
 *               recent messages (matched by name or alias); rare names count
 *               more, and the character's own name doesn't count
 *   thread      the memory belongs to a story thread active in recent batches
 *   importance  1–10, rated by the memory model when the memory was written
 *   recency     newer memories score higher, halving every `halfLife` memories
 *
 * Everything runs in the browser in a few milliseconds.
 *
 * AGPL-3.0
 */

const STOPWORDS = new Set((
    'a an and are as at be been being but by can could did do does doing done for from had has have having he her ' +
    'here hers herself him himself his how i if in into is it its itself just me more most my myself no nor not now of ' +
    'off on once only or other our ours ourselves out over own same she should so some such than that the their theirs ' +
    'them themselves then there these they this those through to too under until up very was we were what when where ' +
    'which while who whom why will with would you your yours yourself yourselves also again about above after against ' +
    'all any because before below between both down during each few further let said says say told tell asked ask ' +
    'went go goes going got get gets one two still even back yes okay oh well like just really much many'
).split(' '));

/** Light English stemmer: enough to match "keys"/"key", "hidden"/"hide" is out of scope. */
function stem(w) {
    if (w.length > 5 && w.endsWith('ing')) return w.slice(0, -3);
    if (w.length > 4 && w.endsWith('ied')) return w.slice(0, -3) + 'y';
    if (w.length > 4 && w.endsWith('ies')) return w.slice(0, -3) + 'y';
    if (w.length > 4 && w.endsWith('ed')) return w.slice(0, -2);
    if (w.length > 4 && w.endsWith('es') && /(ss|sh|ch|x|z)es$/.test(w)) return w.slice(0, -2);
    if (w.length > 3 && w.endsWith('s') && !w.endsWith('ss')) return w.slice(0, -1);
    return w;
}

export function normText(t) {
    // Drop accents (é → e), then put letters back together, so Japanese が stays one character for the word splitter.
    return String(t || '').toLowerCase().normalize('NFKD').replace(/[̀-ͯ]/g, '').normalize('NFC');
}

// The browser's word splitter knows where words start and end in every language,
// including ones written without spaces (Japanese, Chinese, Thai). Splitting on
// spaces or runs of letters would turn a whole Japanese sentence into one "word".
const segmenter = typeof Intl !== 'undefined' && Intl.Segmenter ? new Intl.Segmenter(undefined, { granularity: 'word' }) : null;

/** The words of a text, in order, as they are written. */
export function words(text) {
    const t = String(text || '');
    if (segmenter) return [...segmenter.segment(t)].filter(x => x.isWordLike).map(x => x.segment);
    return t.match(/[\p{L}\p{N}]+(?:['’][\p{L}]+)*/gu) || [];
}

/** Cut a text after `max` words, keeping its own spacing and punctuation up to there. */
export function limitWords(text, max) {
    const t = String(text || '');
    if (!(max > 0)) return t;
    if (!segmenter) {
        const parts = t.split(/(\s+)/);
        let n = 0;
        let out = '';
        for (const part of parts) {
            if (part.trim() && ++n > max) break;
            out += part;
        }
        return out.trimEnd();
    }
    let n = 0;
    for (const x of segmenter.segment(t)) {
        if (x.isWordLike && ++n > max) return t.slice(0, x.index).trimEnd();
    }
    return t;
}

// One letter in a script written with spaces ("a", "I", "5") says nothing; one Japanese or Chinese character can be a word.
const tooShort = (w) => w.length < 2 && /^[\p{Script=Latin}\p{Script=Greek}\p{Script=Cyrillic}\p{N}]$/u.test(w);

export function tokenize(text) {
    const out = [];
    for (const raw of words(normText(text))) {
        const w = raw.replace(/['’]s$/, '').replace(/['’]/g, '');
        if (!w || tooShort(w) || STOPWORDS.has(w)) continue;
        out.push(stem(w));
    }
    return out;
}

/** Matcher for "does this name appear in the text" (whole words, accent-insensitive, any language). */
export function makeMentionMatcher(text) {
    // "Gorin's" counts as Gorin.
    const plain = (t) => words(normText(t)).map(w => w.replace(/['’]s$/, '')).join(' ');
    const hay = ` ${plain(text)} `;
    const cache = new Map();
    return (name) => {
        const n = plain(name);
        if (!n || (n.length < 2 && tooShort(n))) return false;
        if (!cache.has(n)) cache.set(n, hay.includes(` ${n} `));
        return cache.get(n);
    };
}

function bm25Scores(docTokens, queryTokens, k1 = 1.2, b = 0.75) {
    const N = docTokens.length;
    if (!N) return [];
    const avgdl = docTokens.reduce((a, d) => a + d.length, 0) / N || 1;
    const df = new Map();
    for (const d of docTokens) for (const t of new Set(d)) df.set(t, (df.get(t) || 0) + 1);
    const q = [...new Set(queryTokens)];
    return docTokens.map((d) => {
        if (!d.length) return 0;
        const tf = new Map();
        for (const t of d) tf.set(t, (tf.get(t) || 0) + 1);
        let s = 0;
        for (const t of q) {
            const f = tf.get(t);
            if (!f) continue;
            const n = df.get(t) || 0;
            const idf = Math.log(1 + (N - n + 0.5) / (n + 0.5));
            s += idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * d.length / avgdl));
        }
        return s;
    });
}

/**
 * @param {object} p
 * @param {{id:any, text:string, entities:string[][], importance:number, thread:string, order:number}[]} p.docs
 *        entities: one array per entity, [name, ...aliases]; order: higher = newer
 * @param {string} p.query
 * @param {Set<string>} p.activeThreads - normalized thread names
 * @param {{relevance:number, entities:number, thread:number, importance:number, recency:number}} p.weights
 * @param {number} p.halfLife
 * @param {string[]} [p.ownerNames] - the character's own name(s): every memory involves them, so they say nothing
 * @returns {{id:any, score:number, parts:object}[]} best first
 */
export function rankSmart({ docs, query, activeThreads, weights, halfLife, ownerNames = [] }) {
    if (!docs.length) return [];
    const tokens = docs.map(d => tokenize(`${d.text} ${d.thread || ''} ${(d.entities || []).flat().join(' ')}`));
    const raw = bm25Scores(tokens, tokenize(query));
    const max = Math.max(...raw, 0);
    const mentioned = makeMentionMatcher(query);

    // Entities: a name that appears in few of this character's memories tells more
    // than one that appears in all of them (same idea as BM25's idf).
    const owners = new Set(ownerNames.map(n => normText(n).trim()));
    const entSets = docs.map(d => (d.entities || [])
        .filter(names => !names.some(n => owners.has(normText(n).trim())))
        .map(names => ({ id: normText(names[0]).trim(), names })));
    const entDf = new Map();
    for (const list of entSets) for (const id of new Set(list.map(x => x.id))) entDf.set(id, (entDf.get(id) || 0) + 1);
    const entRaw = entSets.map(list => {
        let sum = 0;
        for (const x of list) {
            if (x.names.some(n => mentioned(n))) sum += Math.log(1 + docs.length / (entDf.get(x.id) || 1));
        }
        return sum;
    });
    const entMax = Math.max(...entRaw, 0);
    const newestFirst = [...docs].sort((a, b) => b.order - a.order);
    const age = new Map(newestFirst.map((d, i) => [d.id, i]));
    const hl = Math.max(1, Number(halfLife) || 25);

    return docs.map((d, i) => {
        const relevance = max > 0 ? raw[i] / max : 0;
        const entities = entMax > 0 ? entRaw[i] / entMax : 0;
        const thread = d.thread && activeThreads.has(normText(d.thread).trim()) ? 1 : 0;
        const importance = Math.max(0, Math.min(1, ((Number(d.importance) || 5) - 1) / 9));
        const recency = Math.pow(0.5, age.get(d.id) / hl);
        const parts = { relevance, entities, thread, importance, recency };
        const score = Object.entries(parts).reduce((a, [k, v]) => a + (Number(weights[k]) || 0) * v, 0);
        return { id: d.id, score, parts };
    }).sort((a, b) => b.score - a.score);
}

/** Rank by relevance alone (used to pick existing memories to show the extractor). */
export function rankByText(docs, query, topK) {
    const tokens = docs.map(d => tokenize(d.text));
    const raw = bm25Scores(tokens, tokenize(query));
    return docs.map((d, i) => ({ id: d.id, score: raw[i] }))
        .filter(r => r.score > 0)
        .sort((a, b) => b.score - a.score)
        .slice(0, topK);
}
