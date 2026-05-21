import * as tf from '@tensorflow/tfjs';
import * as mobilenet from '@tensorflow-models/mobilenet';

let model = null;

/**
 * Loads the MobileNet v2 model (alpha=1.0) and caches it.
 * @returns {Promise<mobilenet.MobileNet>} Loaded model instance
 */
export async function loadModel() {
    if (model) return model;
    model = await mobilenet.load({
        version: 2,
        alpha: 1.0
    });
    console.log('Model loaded');
    return model;
}

/**
 * Extracts only the embedding vector from a canvas image.
 * @param {HTMLCanvasElement} canvas - Input canvas (expected size 224x224)
 * @returns {Promise<Float32Array>} 1024-dimensional embedding
 */
export async function getEmbedding(canvas) {
    const net = await loadModel();
    const embeddingTensor = net.infer(canvas, { embedding: true });
    const embedding = await embeddingTensor.data();
    embeddingTensor.dispose();
    return new Float32Array(embedding);
}

/**
 * Extracts embedding vector and top-K class predictions from a canvas image.
 * @param {HTMLCanvasElement} canvas - Input canvas (expected size 224x224)
 * @param {number} topK - Number of top predictions to return
 * @returns {Promise<{embedding: Float32Array, labels: Array}>}
 */
export async function getEmbeddingAndLabels(canvas, topK = 3) {
    const net = await loadModel();
    const embeddingTensor = net.infer(canvas, { embedding: true });
    const embedding = await embeddingTensor.data();
    embeddingTensor.dispose();
    
    const predictions = await net.classify(canvas, topK);
    
    return { embedding: new Float32Array(embedding), labels: predictions };
}