import React, { useState, useRef } from 'react';
import { useDropzone } from 'react-dropzone';
import { extractFrames } from './utils/videoProcessor';
import { loadModel, getEmbedding, getEmbeddingAndLabels } from './utils/embeddingGenerator';
import { computeUMAP } from './utils/umapProjection';
import EmbeddingHeatmap from './components/EmbeddingHeatmap';
import { kmeans } from 'ml-kmeans';

/**
 * Aggregates per‑cluster dominant labels by summing prediction probabilities.
 * @param {Array} pointsData - Array of objects containing `cluster` field
 * @param {Array} framePredictions - Array of top‑K predictions for each frame
 * @param {number} topK - Number of top labels to return per cluster
 * @returns {Object} Mapping cluster ID -> array of {className, totalProb}
 */
function getDominantLabelsPerCluster(pointsData, framePredictions, topK = 2) {
    const clusterScores = {}; // { clusterId: { className: totalProb } }
    
    for (let i = 0; i < pointsData.length; i++) {
        const clusterId = pointsData[i].cluster;
        const predictions = framePredictions[i];
        if (!predictions) continue;
        
        if (!clusterScores[clusterId]) {
            clusterScores[clusterId] = {};
        }
        for (const pred of predictions) {
            const className = pred.className;
            const prob = pred.probability;
            clusterScores[clusterId][className] = (clusterScores[clusterId][className] || 0) + prob;
        }
    }
    
    // For each cluster, take top‑K by summed probability
    const result = {};
    for (const [clusterId, scores] of Object.entries(clusterScores)) {
        const sorted = Object.entries(scores).sort((a,b) => b[1] - a[1]);
        const top = sorted.slice(0, topK).map(([className, totalProb]) => ({ className, totalProb }));
        result[clusterId] = top;
    }
    return result;
}

function App() {
    // UI state
    const [processing, setProcessing] = useState(false);
    const [progress, setProgress] = useState({ stage: '', percent: 0 });
    const [points, setPoints] = useState(null);
    const [numFrames, setNumFrames] = useState(0);
    const [videoUrl, setVideoUrl] = useState(null);
    const videoRef = useRef(null);
    const [clusterLabels, setClusterLabels] = useState({});
    
    // Precomputed mode state
    const [precomputedEmbeddings, setPrecomputedEmbeddings] = useState(null);
    const [precomputedTimestamps, setPrecomputedTimestamps] = useState(null);
    const [precomputedVideoFile, setPrecomputedVideoFile] = useState(null);
    
    // Shared UMAP parameters
    const [params, setParams] = useState({
        frameStep: 0.5,
        maxFrames: 500,
        nNeighbors: 15,
        minDist: 0.1,
        spread: 1.0
    });
    
    /**
     * Runs UMAP projection on embeddings, applies k‑means clustering on the 2D points,
     * and updates the heatmap data.
     * @param {Array} embeddings - List of embedding vectors
     * @param {Array} timestamps - Corresponding timestamps for each frame
     */
    const runUmapOnEmbeddings = async (embeddings, timestamps) => {
        if (!embeddings || embeddings.length < 2) return;
        const umapParams = {
            nNeighbors: Math.min(params.nNeighbors, embeddings.length - 1),
            minDist: params.minDist,
            spread: params.spread
        };
        const coords = await computeUMAP(embeddings, umapParams);
        const pointsData = coords.map((c, idx) => ({
            x: c.x,
            y: c.y,
            frameIdx: idx,
            timestamp: timestamps[idx]
        }));
        // Clustering on 2D coordinates
        const vectors = pointsData.map(p => [p.x, p.y]);
        const kmeansResult = kmeans(vectors, 10);
        console.log('Cluster counts:', kmeansResult.clusters)
        pointsData.forEach((p, idx) => { p.cluster = kmeansResult.clusters[idx]; });
        setPoints(pointsData);
        setNumFrames(pointsData.length);
        setClusterLabels({})
    };
    
    // --- Live processing ---
    const onDrop = async (acceptedFiles) => {
        const videoFile = acceptedFiles[0];
        if (!videoFile) return;
        const url = URL.createObjectURL(videoFile);
        setVideoUrl(url);
        setPrecomputedEmbeddings(null);
        setProcessing(true);
        setPoints(null);
        try {
            setProgress({ stage: 'Extracting frames...', percent: 0 });
            const { frames, timestamps } = await extractFrames(videoFile, params.frameStep, params.maxFrames);
            setNumFrames(frames.length);
            if (frames.length < 2) throw new Error(`Only ${frames.length} frames extracted.`);
            
            setProgress({ stage: 'Loading AI model...', percent: 10 });
            await loadModel();
            
            const embeddings = [];
            const framePredictions = [];
            for (let i = 0; i < frames.length; i++) {
                // Get both embedding vector and top‑3 class predictions
                const { embedding, labels } = await getEmbeddingAndLabels(frames[i]);
                const emb = await getEmbedding(frames[i]);
                embeddings.push(embedding);
                framePredictions.push(labels);
                setProgress({ stage: 'Computing embeddings...', percent: 10 + (i / frames.length) * 60 });
            }
            
            setProgress({ stage: 'UMAP projection...', percent: 80 });
            const umapParams = {
                nNeighbors: Math.min(params.nNeighbors, frames.length - 1),
                minDist: params.minDist,
                spread: params.spread
            };
            const coords = await computeUMAP(embeddings, umapParams);
            const pointsData = coords.map((c, idx) => ({
                x: c.x,
                y: c.y,
                frameIdx: idx,
                timestamp: timestamps[idx]
            }));
            const vectors = pointsData.map(p => [p.x, p.y]);
            const kmeansResult = kmeans(vectors, 10);
            pointsData.forEach((p, idx) => { p.cluster = kmeansResult.clusters[idx]; });

            // Compute per‑cluster dominant labels from the model predictions
            const dominantLabels = getDominantLabelsPerCluster(pointsData, framePredictions, 2);
            setClusterLabels(dominantLabels);

            setPoints(pointsData);
            setProgress({ stage: 'Done!', percent: 100 });
        } catch (err) {
            console.error(err);
            alert('Live processing error: ' + err.message);
            if (videoUrl) URL.revokeObjectURL(videoUrl);
            setVideoUrl(null);
        } finally {
            setProcessing(false);
        }
    };
    
    // --- Precomputed mode handlers ---
    const handleJsonSelect = (e) => {
        const file = e.target.files[0];
        if (!file) return;
        const reader = new FileReader();
        reader.onload = (ev) => {
            try {
                const data = JSON.parse(ev.target.result);
                if (!data.embeddings || !data.timestamps) {
                    throw new Error('JSON must contain "embeddings" and "timestamps"');
                }
                setPrecomputedEmbeddings(data.embeddings);
                setPrecomputedTimestamps(data.timestamps);
                // Run UMAP immediately with current parameters
                runUmapOnEmbeddings(data.embeddings, data.timestamps);
                alert(`Loaded ${data.embeddings.length} embeddings. UMAP will run in browser.`);
            } catch (err) {
                alert('Error parsing JSON: ' + err.message);
            }
        };
        reader.readAsText(file);
    };
    
    const handleVideoSelect = (e) => {
        const file = e.target.files[0];
        if (file) {
            setPrecomputedVideoFile(file);
            const url = URL.createObjectURL(file);
            setVideoUrl(url);
        }
    };
    
    // Recompute UMAP when user changes parameters (for precomputed mode)
    const recomputeUmap = async () => {
        if (precomputedEmbeddings && precomputedTimestamps) {
            await runUmapOnEmbeddings(precomputedEmbeddings, precomputedTimestamps);
        } else {
            alert('No precomputed embeddings loaded.');
        }
    };
    
    const { getRootProps, getInputProps } = useDropzone({ onDrop, accept: { 'video/*': [] } });
    
    const handleParamChange = (e) => {
        setParams({ ...params, [e.target.name]: parseFloat(e.target.value) });
    };
    
    const handlePointClick = (point) => {
        if (videoRef.current && point.timestamp !== undefined) {
            videoRef.current.currentTime = point.timestamp;
            videoRef.current.pause();
        }
    };
    
    return (
        <div style={{ padding: '20px', fontFamily: 'Arial', height: '100vh', display: 'flex', flexDirection: 'column' }}>
            <h1>Video Embedding Explorer</h1>
            
            {/* Two input modes: live video or precomputed embeddings */}
            <div style={{ display: 'flex', gap: '30px', marginBottom: '20px', flexWrap: 'wrap' }}>
                {/* Live processing card */}
                <div style={{ flex: 1, border: '1px solid #ccc', borderRadius: '8px', padding: '15px' }}>
                    <h3>Live Processing</h3>
                    <div {...getRootProps()} style={{ border: '2px dashed gray', padding: '20px', textAlign: 'center', cursor: 'pointer', marginTop: '10px' }}>
                        <input {...getInputProps()} />
                        <p>📹 Drag & drop a video or click to select</p>
                        <p style={{ fontSize: '0.8em', color: '#666' }}>MP4, AVI, MOV</p>
                    </div>
                </div>
                
                {/* Precomputed mode card */}
                <div style={{ flex: 1, border: '1px solid #ccc', borderRadius: '8px', padding: '15px' }}>
                    <h3>⚡ Load Precomputed Embeddings</h3>
                    <div style={{ marginTop: '10px' }}>
                        <label>JSON (embeddings): </label>
                        <input type="file" accept=".json" onChange={handleJsonSelect} />
                    </div>
                    <div style={{ marginTop: '10px' }}>
                        <label>Video file: </label>
                        <input type="file" accept="video/*" onChange={handleVideoSelect} />
                    </div>
                    <button onClick={recomputeUmap} style={{ marginTop: '15px', padding: '8px 16px', cursor: 'pointer' }}>
                        Recompute UMAP
                    </button>
                    <p style={{ fontSize: '0.8em', color: '#666', marginTop: '10px' }}>
                        JSON must contain "embeddings" (list of lists) and "timestamps".
                    </p>
                </div>
            </div>
            
            {/* Parameters (shared, can be adjusted) */}
            <div style={{ marginBottom: '20px', padding: '15px', border: '1px solid #ccc', borderRadius: '8px' }}>
                <h3>⚙️ UMAP Parameters (live & precomputed)</h3>
                <div style={{ display: 'flex', gap: '15px', flexWrap: 'wrap' }}>
                    <label>nNeighbors: <input type="number" name="nNeighbors" value={params.nNeighbors} step="1" min="2" onChange={handleParamChange} /></label>
                    <label>minDist: <input type="number" name="minDist" value={params.minDist} step="0.05" min="0.01" max="0.99" onChange={handleParamChange} /></label>
                    <label>spread: <input type="number" name="spread" value={params.spread} step="0.2" min="0.5" onChange={handleParamChange} /></label>
                </div>
                {precomputedEmbeddings && (
                    <button onClick={recomputeUmap} style={{ marginTop: '10px', padding: '5px 10px' }}>Apply new UMAP parameters</button>
                )}
            </div>
            
            {/* Progress indicator */}
            {processing && (
                <div style={{ marginBottom: '20px' }}>
                    <h3>{progress.stage}</h3>
                    <progress value={progress.percent} max="100" style={{ width: '100%' }} />
                    {numFrames > 0 && <p>📊 Frames extracted: {numFrames}</p>}
                </div>
            )}
            
            {/* Main content */}
            {videoUrl && (
                <div style={{ display: 'flex', flex: 1, gap: '20px', minHeight: 0 }}>
                    <div style={{ flex: 1, overflow: 'hidden', border: '1px solid #ddd', borderRadius: '8px', padding: '10px' }}>
                        {points ? (
                            <EmbeddingHeatmap points={points} onPointClick={handlePointClick} clusterLabels={clusterLabels}/>
                        ) : (
                            <div style={{ textAlign: 'center', padding: '40px', color: '#888' }}>
                                {processing ? 'Processing video...' : 'Load embeddings or drop a video'}
                            </div>
                        )}
                    </div>
                    <div style={{ flex: 1, display: 'flex', flexDirection: 'column', border: '1px solid #ddd', borderRadius: '8px', padding: '10px' }}>
                        <h3>Video Player</h3>
                        <video ref={videoRef} src={videoUrl} controls style={{ width: '100%', maxHeight: '500px', background: 'black' }} />
                        {points && (
                            <p style={{ marginTop: '10px', fontSize: '0.9em', color: '#555' }}>
                                💡 Click any heatmap point – video seeks to that frame.
                            </p>
                        )}
                    </div>
                </div>
            )}
        </div>
    );
}

export default App;