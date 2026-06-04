import * as tf from '@tensorflow/tfjs';
import { createEncoder, simpleLoss } from './contrastiveModel';
import { buildPairs } from './contrastiveData';

// Force CPU backend (but still fails)
await tf.setBackend('webgl');
await tf.ready();
console.log('Backend:', tf.getBackend());

// Synthetic test that demonstrates the failure
console.log('=== SYNTHETIC TEST ===');
const testInput = tf.ones([2, 112, 112, 3]);
const testTarget = tf.ones([2, 16]);
const testModel = tf.sequential();
testModel.add(tf.layers.flatten({inputShape: [112,112,3]}));
testModel.add(tf.layers.dense({units: 16}));
const testOptimizer = tf.train.adam(0.1);
const testLoss = () => tf.losses.meanSquaredError(testModel.predict(testInput), testTarget).mean();
const testLossTensor = testOptimizer.minimize(testLoss);
if (testLossTensor) {
    console.log('Synthetic test succeeded');
    testLossTensor.dispose();
} else {
    console.error('Synthetic test FAILED: optimizer.minimize returned null');
}
testModel.dispose();
testInput.dispose();
testTarget.dispose();
console.log('=== END OF TEST ===\n');

function canvasToTensor(canvas) {
    let tensor = tf.browser.fromPixels(canvas).toFloat();
    tensor = tensor.resizeNearestNeighbor([112, 112]);
    tensor = tensor.div(255.0);
    return tensor;
}

function canvasArrayToTensor(canvases) {
    if (!canvases.length) return null;
    const tensors = canvases.map(c => canvasToTensor(c));
    return tf.stack(tensors);
}

export async function trainContrastive(frames, timestamps, onProgress) {
    console.log('Creating model...');
    const model = createEncoder();
    console.log('Model created. Weights:', model.weights.length);
    
    const optimizer = tf.train.adam(0.001);
    const batchSize = 8;
    const maxEpochs = 2;
    
    const pairs = buildPairs(frames, timestamps);
    console.log('Total pairs:', pairs.length);
    if (pairs.length === 0) {
        console.error('No pairs for training');
        return null;
    }
    
    for (let epoch = 0; epoch < maxEpochs; epoch++) {
        const numBatches = Math.ceil(pairs.length / batchSize);
        let epochLoss = 0;
        let validBatches = 0;
        
        for (let batchIdx = 0; batchIdx < numBatches; batchIdx++) {
            const batch = pairs.slice(batchIdx * batchSize, (batchIdx + 1) * batchSize);
            if (batch.length === 0) continue;
            
            const anchorsTensor = canvasArrayToTensor(batch.map(p => p.anchor));
            const positivesTensor = canvasArrayToTensor(batch.map(p => p.positive));
            if (!anchorsTensor || !positivesTensor) {
                console.warn(`Batch ${batchIdx}: cannot create tensors`);
                continue;
            }
            
            const lossFunction = () => tf.tidy(() => {
                const anchorEmb = model.predict(anchorsTensor);
                const positiveEmb = model.predict(positivesTensor);
                return simpleLoss(anchorEmb, positiveEmb);
            });
            
            const lossTensor = optimizer.minimize(lossFunction);
            if (!lossTensor) {
                console.warn(`Batch ${batchIdx}: optimizer.minimize returned null`);
                tf.dispose([anchorsTensor, positivesTensor]);
                continue;
            }
            
            const lossValue = await lossTensor.data();
            epochLoss += lossValue[0];
            validBatches++;
            lossTensor.dispose();
            tf.dispose([anchorsTensor, positivesTensor]);
            
            onProgress({ epoch, batch: batchIdx, loss: epochLoss / validBatches });
            await tf.nextFrame();
        }
        if (validBatches === 0) {
            console.error('No successful pairs');
            break;
        }
    }
    return model;
}