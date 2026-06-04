export function buildPairs(frames, timestamps) {
    const pairs = [];
    for (let i = 0; i < frames.length - 1; i++) {
        const anchor = frames[i];
        const positive = frames[i+1];
        const negatives = [];
        for (let k = 0; k < 2; k++) {
            let negIdx;
            do { negIdx = Math.floor(Math.random() * frames.length); } 
            while (negIdx === i || negIdx === i+1);
            negatives.push(frames[negIdx]);
        }
        pairs.push({anchor, positive, negatives});
    }
    return pairs;
}