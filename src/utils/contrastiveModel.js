import * as tf from '@tensorflow/tfjs';

export function createEncoder(inputShape = [112, 112, 3]) {
    const input = tf.input({shape: inputShape});
    let x = tf.layers.conv2d({filters: 32, kernelSize: 3, activation: 'relu', padding: 'same'}).apply(input);
    x = tf.layers.maxPooling2d({poolSize: 2}).apply(x);
    x = tf.layers.conv2d({filters: 64, kernelSize: 3, activation: 'relu', padding: 'same'}).apply(x);
    x = tf.layers.maxPooling2d({poolSize: 2}).apply(x);
    x = tf.layers.conv2d({filters: 128, kernelSize: 3, activation: 'relu', padding: 'same'}).apply(x);
    x = tf.layers.maxPooling2d({poolSize: 2}).apply(x);
    x = tf.layers.flatten().apply(x);
    x = tf.layers.dense({units: 128, activation: 'relu'}).apply(x);
    const output = tf.layers.dense({units: 64}).apply(x);
    return tf.model({inputs: input, outputs: output});
}

export function simpleLoss(anchor, positive) {
    return tf.tidy(() => {
        return tf.losses.meanSquaredError(anchor, positive).mean();
    });
}