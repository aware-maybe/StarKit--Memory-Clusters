/**
 * Memory Clusters — Vectorization
 *
 * Turns memory entries into embeddings and ranks them against the recent chat,
 * so each character only recalls the memories that matter right now.
 *
 * Four sources:
 *   st_transformers  SillyTavern's built-in local embedding model (no key, no setup)
 *   st_vectors       Whatever source SillyTavern's Vector Storage extension is set to
 *                    (OpenAI, Cohere, Ollama, llama.cpp, ...), using the keys saved in ST
 *   ollama           An Ollama instance (/api/embed)
 *   openai           Any OpenAI-compatible /v1/embeddings endpoint
 *
 * The two SillyTavern sources store vectors on the ST server (one collection per
 * character). The two direct sources embed in the browser and keep vectors in
 * IndexedDB, keyed by model and text, so an entry is only embedded again when
 * its text changes (including edits made by hand in the World Info editor).
 *
 * AGPL-3.0
 */

import { fetchWithProxyFallback, ConnectionError } from './connectionutil.js';

const LOG = '[MemoryClusters][Vectors]';

export const VEC_SOURCE = Object.freeze({
    ST_LOCAL: 'st_transformers',
    ST_VECTORS: 'st_vectors',
    OLLAMA: 'ollama',
    OPENAI: 'openai',
});

const COLLECTION_PREFIX = 'memclusters_';
const EMBED_BATCH = 32;          // texts per embedding request (direct sources)
const DB_NAME = 'MemoryClustersVectors';
const DB_STORE = 'embeddings';

// ─── Hashing ─────────────────────────────────────────────────────────

/** cyrb53: fast, stable 53-bit string hash (safe as a JS number and as ST's numeric vector hash). */
export function hashText(str, seed = 0) {
    let h1 = 0xdeadbeef ^ seed;
    let h2 = 0x41c6ce57 ^ seed;
    for (let i = 0; i < str.length; i++) {
        const ch = str.charCodeAt(i);
        h1 = Math.imul(h1 ^ ch, 2654435761);
        h2 = Math.imul(h2 ^ ch, 1597334677);
    }
    h1 = Math.imul(h1 ^ (h1 >>> 16), 2246822507) ^ Math.imul(h2 ^ (h2 >>> 13), 3266489909);
    h2 = Math.imul(h2 ^ (h2 >>> 16), 2246822507) ^ Math.imul(h1 ^ (h1 >>> 13), 3266489909);
    return 4294967296 * (2097151 & h2) + (h1 >>> 0);
}

function sanitizeCollection(key) {
    return (COLLECTION_PREFIX + String(key)).replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, 180);
}

export function isServerSource(settings) {
    return settings.vecSource === VEC_SOURCE.ST_LOCAL || settings.vecSource === VEC_SOURCE.ST_VECTORS;
}

function modelKey(settings) {
    switch (settings.vecSource) {
        case VEC_SOURCE.OLLAMA: return `ollama:${settings.vecOllamaModel}`;
        case VEC_SOURCE.OPENAI: return `openai:${settings.vecOpenaiUrl}:${settings.vecOpenaiModel}`;
        default: return settings.vecSource;
    }
}

// ─── IndexedDB cache (direct sources) ────────────────────────────────

let dbPromise = null;
const memCache = new Map();

function openDb() {
    if (dbPromise) return dbPromise;
    dbPromise = new Promise((resolve) => {
        try {
            const req = indexedDB.open(DB_NAME, 1);
            req.onupgradeneeded = () => req.result.createObjectStore(DB_STORE);
            req.onsuccess = () => resolve(req.result);
            req.onerror = () => { console.warn(LOG, 'IndexedDB unavailable, using memory only.'); resolve(null); };
        } catch (e) {
            console.warn(LOG, 'IndexedDB unavailable, using memory only.', e);
            resolve(null);
        }
    });
    return dbPromise;
}

async function cacheGet(keys) {
    const out = new Map();
    const missing = [];
    for (const k of keys) {
        if (memCache.has(k)) out.set(k, memCache.get(k));
        else missing.push(k);
    }
    if (!missing.length) return out;
    const db = await openDb();
    if (!db) return out;
    await new Promise((resolve) => {
        const tx = db.transaction(DB_STORE, 'readonly');
        const store = tx.objectStore(DB_STORE);
        for (const k of missing) {
            const r = store.get(k);
            r.onsuccess = () => {
                if (r.result) {
                    const v = r.result instanceof Float32Array ? r.result : Float32Array.from(r.result);
                    memCache.set(k, v);
                    out.set(k, v);
                }
            };
        }
        tx.oncomplete = resolve;
        tx.onerror = resolve;
        tx.onabort = resolve;
    });
    return out;
}

async function cachePut(entries) {
    for (const [k, v] of entries) memCache.set(k, v);
    const db = await openDb();
    if (!db) return;
    await new Promise((resolve) => {
        const tx = db.transaction(DB_STORE, 'readwrite');
        const store = tx.objectStore(DB_STORE);
        for (const [k, v] of entries) store.put(v, k);
        tx.oncomplete = resolve;
        tx.onerror = resolve;
        tx.onabort = resolve;
    });
}

export async function clearLocalCache() {
    memCache.clear();
    const db = await openDb();
    if (!db) return;
    await new Promise((resolve) => {
        const tx = db.transaction(DB_STORE, 'readwrite');
        tx.objectStore(DB_STORE).clear();
        tx.oncomplete = resolve;
        tx.onerror = resolve;
    });
}

// ─── Direct embedding requests ───────────────────────────────────────

async function embedOllama(settings, texts) {
    const base = (settings.vecOllamaUrl || '').replace(/\/+$/, '');
    if (!base) throw new ConnectionError('Ollama embedding URL is not set.', { retryable: false });
    if (!settings.vecOllamaModel) throw new ConnectionError('Ollama embedding model is not set.', { retryable: false });
    const res = await fetchWithProxyFallback(`${base}/api/embed`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model: settings.vecOllamaModel, input: texts }),
    });
    if (!res.ok) {
        const t = await res.text().catch(() => '');
        throw new ConnectionError(`Ollama embeddings failed (${res.status}): ${t}`, { retryable: res.status >= 500, status: res.status });
    }
    const data = await res.json();
    if (!Array.isArray(data?.embeddings) || data.embeddings.length !== texts.length) {
        throw new ConnectionError('Ollama returned an unexpected embeddings response.', { retryable: false });
    }
    return data.embeddings;
}

async function embedOpenAI(settings, texts) {
    let base = (settings.vecOpenaiUrl || '').replace(/\/+$/, '');
    if (!base) throw new ConnectionError('Embedding endpoint URL is not set.', { retryable: false });
    if (!settings.vecOpenaiModel) throw new ConnectionError('Embedding model is not set.', { retryable: false });
    let endpoint = base;
    if (!endpoint.endsWith('/embeddings')) {
        endpoint += endpoint.endsWith('/v1') ? '/embeddings' : '/v1/embeddings';
    }
    const headers = { 'Content-Type': 'application/json' };
    if (settings.vecOpenaiKey) headers.Authorization = `Bearer ${settings.vecOpenaiKey}`;
    const res = await fetchWithProxyFallback(endpoint, {
        method: 'POST',
        headers,
        body: JSON.stringify({ model: settings.vecOpenaiModel, input: texts }),
    });
    if (!res.ok) {
        const t = await res.text().catch(() => '');
        throw new ConnectionError(`Embeddings request failed (${res.status}): ${t}`, { retryable: res.status >= 500 || res.status === 429, status: res.status });
    }
    const data = await res.json();
    const rows = Array.isArray(data?.data) ? [...data.data] : null;
    if (!rows || rows.length !== texts.length) {
        throw new ConnectionError('Embedding endpoint returned an unexpected response.', { retryable: false });
    }
    rows.sort((a, b) => (a.index ?? 0) - (b.index ?? 0));
    return rows.map(r => r.embedding);
}

/** Embed texts with a direct source, using the cache. Returns Float32Arrays in input order. */
async function embedDirect(settings, texts) {
    const mk = modelKey(settings);
    const keys = texts.map(t => `${mk}|${hashText(t)}`);
    const cached = await cacheGet(keys);
    const todo = [];
    keys.forEach((k, i) => { if (!cached.has(k)) todo.push(i); });

    for (let i = 0; i < todo.length; i += EMBED_BATCH) {
        const slice = todo.slice(i, i + EMBED_BATCH);
        const batchTexts = slice.map(j => texts[j]);
        const vectors = settings.vecSource === VEC_SOURCE.OLLAMA
            ? await embedOllama(settings, batchTexts)
            : await embedOpenAI(settings, batchTexts);
        const fresh = [];
        slice.forEach((j, n) => {
            const v = Float32Array.from(vectors[n]);
            cached.set(keys[j], v);
            fresh.push([keys[j], v]);
        });
        await cachePut(fresh);
    }
    return keys.map(k => cached.get(k));
}

function cosine(a, b) {
    let dot = 0, na = 0, nb = 0;
    const n = Math.min(a.length, b.length);
    for (let i = 0; i < n; i++) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    return na && nb ? dot / (Math.sqrt(na) * Math.sqrt(nb)) : 0;
}

// ─── SillyTavern vector store (server sources) ──────────────────────

function stHeaders() {
    return SillyTavern.getContext().getRequestHeaders();
}

/** Request body fields for the chosen ST source, mirroring the Vector Storage extension. */
function stSourceBody(settings) {
    if (settings.vecSource === VEC_SOURCE.ST_LOCAL) return { source: 'transformers' };

    const ctx = SillyTavern.getContext();
    const vs = ctx.extensionSettings?.vectors || {};
    const source = vs.source || 'transformers';
    const tg = ctx.textCompletionSettings || {};
    const oai = ctx.chatCompletionSettings || {};
    const altUrl = vs.use_alt_endpoint ? vs.alt_endpoint_url : null;
    const body = { source };

    switch (source) {
        case 'ollama':
            body.model = vs.ollama_model;
            body.apiUrl = altUrl || tg.server_urls?.ollama;
            body.keep = !!vs.ollama_keep;
            break;
        case 'llamacpp':
            body.apiUrl = altUrl || tg.server_urls?.llamacpp;
            break;
        case 'vllm':
            body.apiUrl = altUrl || tg.server_urls?.vllm;
            body.model = vs.vllm_model;
            break;
        case 'palm':
            body.model = vs.google_model;
            body.api = 'makersuite';
            break;
        case 'vertexai':
            body.model = vs.google_model;
            body.api = 'vertexai';
            body.vertexai_auth_mode = oai.vertexai_auth_mode;
            body.vertexai_region = oai.vertexai_region;
            body.vertexai_express_project_id = oai.vertexai_express_project_id;
            break;
        case 'siliconflow':
            body.model = vs.siliconflow_model;
            body.siliconflow_endpoint = oai.siliconflow_endpoint;
            break;
        case 'workers_ai':
            body.model = vs.workers_ai_model || '@cf/baai/bge-m3';
            body.workers_ai_account_id = oai.workers_ai_account_id;
            break;
        case 'webllm':
        case 'koboldcpp':
        case 'extras':
            throw new ConnectionError(
                `Vector Storage source "${source}" embeds in the browser and can't be shared. ` +
                'Pick "SillyTavern local (Transformers)" or a direct source in Memory Clusters instead.',
                { retryable: false },
            );
        default:
            if (vs[`${source}_model`]) body.model = vs[`${source}_model`];
            break;
    }
    return body;
}

async function stPost(path, body) {
    const res = await fetch(`/api/vector/${path}`, {
        method: 'POST',
        headers: stHeaders(),
        body: JSON.stringify(body),
    });
    if (!res.ok) {
        const t = await res.text().catch(() => '');
        throw new ConnectionError(`SillyTavern vector ${path} failed (${res.status}) ${t}`.trim(), { retryable: res.status >= 500, status: res.status });
    }
    const type = res.headers.get('content-type') || '';
    return type.includes('json') ? res.json() : null;
}

/** Make the ST collection hold exactly these texts. items: [{ text }] */
async function stSync(settings, collectionKey, items) {
    const base = stSourceBody(settings);
    const collectionId = sanitizeCollection(collectionKey);
    const saved = new Set(((await stPost('list', { ...base, collectionId })) || []).map(Number));
    const wanted = new Map();
    for (const it of items) {
        if (it.text) wanted.set(hashText(it.text), it.text);
    }
    const toInsert = [...wanted].filter(([h]) => !saved.has(h)).map(([hash, text], index) => ({ hash, text, index }));
    const toDelete = [...saved].filter(h => !wanted.has(Number(h)));
    if (toDelete.length) await stPost('delete', { ...base, collectionId, hashes: toDelete });
    for (let i = 0; i < toInsert.length; i += EMBED_BATCH) {
        await stPost('insert', { ...base, collectionId, items: toInsert.slice(i, i + EMBED_BATCH) });
    }
    return { inserted: toInsert.length, deleted: toDelete.length };
}

// ─── Public API ──────────────────────────────────────────────────────

/**
 * Make sure every item has a vector, so the next search doesn't wait on embedding.
 * @param {object} settings
 * @param {string} collectionKey - one per character
 * @param {{id:any, text:string}[]} items
 */
export async function indexItems(settings, collectionKey, items) {
    if (isServerSource(settings)) return stSync(settings, collectionKey, items);
    const texts = items.map(i => i.text).filter(Boolean);
    if (texts.length) await embedDirect(settings, texts);
    return { inserted: texts.length, deleted: 0 };
}

/**
 * Rank items against a query. Returns [{ id, score }] best first, at most topK,
 * at or above threshold. Scores are null for server sources (ST does not return them).
 */
export async function rankItems(settings, collectionKey, items, queryText, topK, threshold) {
    const valid = items.filter(i => i.text);
    if (!valid.length || !queryText?.trim()) return [];

    if (isServerSource(settings)) {
        await stSync(settings, collectionKey, valid);
        const base = stSourceBody(settings);
        const result = await stPost('query', {
            ...base,
            collectionId: sanitizeCollection(collectionKey),
            searchText: queryText,
            topK,
            threshold,
        });
        const byHash = new Map();
        for (const it of valid) {
            const h = hashText(it.text);
            if (!byHash.has(h)) byHash.set(h, []);
            byHash.get(h).push(it.id);
        }
        const out = [];
        for (const m of result?.metadata || []) {
            for (const id of byHash.get(Number(m.hash)) || []) out.push({ id, score: null });
        }
        return out.slice(0, topK);
    }

    const [queryVec] = await embedDirect(settings, [queryText]);
    const vecs = await embedDirect(settings, valid.map(i => i.text));
    return valid
        .map((it, n) => ({ id: it.id, score: cosine(queryVec, vecs[n]) }))
        .filter(r => r.score >= threshold)
        .sort((a, b) => b.score - a.score)
        .slice(0, topK);
}

/** Remove a character's collection from the ST server (no-op for direct sources). */
export async function purgeCollection(settings, collectionKey) {
    if (!isServerSource(settings)) return;
    try {
        await stPost('purge', { collectionId: sanitizeCollection(collectionKey) });
    } catch (e) {
        console.warn(LOG, 'Purge failed:', e);
    }
}

/** Quick end-to-end check of the configured source. */
export async function testEmbeddings(settings) {
    const a = 'The knight handed Mara a silver key to the vault.';
    const b = 'Mara received a key that opens the vault.';
    const c = 'It rained over the harbor all afternoon.';
    try {
        if (isServerSource(settings)) {
            const key = `__test_${Date.now()}`;
            const ranked = await rankItems(settings, key, [{ id: 'c', text: c }, { id: 'a', text: a }], b, 2, 0);
            await purgeCollection(settings, key);
            const ok = ranked[0]?.id === 'a';
            return { success: ok, message: ok ? 'Embeddings work: the related sentence ranked first.' : `Got a response, but ranking looked off: ${JSON.stringify(ranked)}` };
        }
        const [va, vb, vc] = await embedDirect(settings, [a, b, c]);
        const sim = cosine(va, vb), unrel = cosine(va, vc);
        return {
            success: sim > unrel,
            message: `Embeddings work (${va.length} dimensions). Related: ${sim.toFixed(3)}, unrelated: ${unrel.toFixed(3)}.`,
        };
    } catch (e) {
        return { success: false, message: `Embedding test failed: ${e.message}` };
    }
}
