import { UMAP } from 'umap-js';

/**
 * Computes 2D UMAP projection from embedding vectors.
 *
 * @param {Array<Array<number>|Float32Array>} embeddings - List of embedding vectors
 * @param {Object} userParams - Optional UMAP parameters (nComponents, nNeighbors, minDist, spread, etc.)
 * @returns {Promise<Array<{x: number, y: number}>>} Array of 2D coordinates
 * @throws {Error} If fewer than 2 embeddings are provided
 */
export async function computeUMAP(embeddings, userParams = {}) {
    const nSamples = embeddings.length;
    if (nSamples < 2) {
        throw new Error(`Insufficient samples for projection: ${nSamples}. Need at least 2.`);
    }
    
    // Default parameters: nNeighbors cannot exceed (nSamples - 1)
    const defaultNeighbors = Math.min(15, nSamples - 1);
    const params = {
        nComponents: 2,
        nNeighbors: defaultNeighbors,
        minDist: 0.1,
        spread: 1.0,
        random: Math.random,
        ...userParams
    };
    
    // Final safety check for nNeighbors
    if (params.nNeighbors >= nSamples) {
        params.nNeighbors = Math.max(2, nSamples - 1);
    }

    // Convert embeddings to plain arrays if needed (e.g., Float32Array)
    const data = embeddings.map(e => Array.from(e));
    const umap = new UMAP(params);
    const embedding2d = umap.fit(data);

    // Return as array of objects with x, y properties
    return embedding2d.map(coords => ({ x: coords[0], y: coords[1] }));
}