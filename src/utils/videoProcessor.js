/**
 * Extracts frames from a video file at regular time intervals.
 * @param {File} videoFile - Video file to process
 * @param {number} frameStep - Time interval between frames (seconds)
 * @param {number} maxFrames - Maximum number of frames to extract
 * @param {Function} onProgress - Optional callback (current, total)
 * @returns {Promise<{frames: HTMLCanvasElement[], timestamps: number[]}>}
 */
export async function extractFrames(videoFile, frameStep = 0.5, maxFrames = 500, onProgress = null) {
    return new Promise((resolve, reject) => {
        const video = document.createElement('video');
        video.preload = 'auto';
        video.src = URL.createObjectURL(videoFile);
        
        video.onloadedmetadata = async () => {
            const duration = video.duration;
            const interval = frameStep;
            const totalFrames = Math.min(Math.floor(duration / interval), maxFrames);
            const frames = [];
            const timestamps = [];
            
            for (let i = 0; i < totalFrames; i++) {
                const time = i * interval;
                const frameCanvas = await captureFrame(video, time);
                frames.push(frameCanvas);
                timestamps.push(time);
                
                if (onProgress) onProgress(i + 1, totalFrames);
            }
            
            URL.revokeObjectURL(video.src);
            resolve({ frames, timestamps });
        };
        
        video.onerror = reject;
    });
}

/**
 * Captures a single frame from a video at a specific timestamp.
 * @param {HTMLVideoElement} video - Video element
 * @param {number} time - Timestamp in seconds
 * @returns {Promise<HTMLCanvasElement>} Canvas with the captured frame (112x112)
 */
function captureFrame(video, time) {
    return new Promise((resolve) => {
        video.currentTime = time;
        video.onseeked = () => {
            const canvas = document.createElement('canvas');
            canvas.width = 112;
            canvas.height = 112;
            const ctx = canvas.getContext('2d');
            ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
            resolve(canvas);
        };
    });
}