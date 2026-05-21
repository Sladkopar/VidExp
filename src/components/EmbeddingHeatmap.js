import React, { useEffect, useRef } from 'react';
import * as d3 from 'd3';

// Color scale for clusters
const clusterColors = d3.scaleOrdinal(d3.schemeTableau10);

/**
 * EmbeddingHeatmap Component
 * Renders a 2D scatter plot of embedding points, colored by cluster.
 * Displays a legend showing the dominant label for each cluster.
 *
 * @param {Array} points - Array of objects with x, y, cluster properties
 * @param {Function} onPointClick - Callback when a point is clicked, receives the point data
 * @param {Object} clusterLabels - Maps cluster ID to an array of top labels (e.g., [{className, totalProb}])
 */
const EmbeddingHeatmap = ({ points, onPointClick, clusterLabels = {} }) => {
    const svgRef = useRef();
    
    useEffect(() => {
        // Error for empty points
        if (!points || points.length === 0) return;
        
        // Get SVG container dimensions
        const width = svgRef.current.clientWidth;
        const height = svgRef.current.clientHeight;
        const svg = d3.select(svgRef.current);
        svg.selectAll('*').remove(); // Clear previous render
        
        // Compute scales for x and y coordinates, margins
        const xExtent = d3.extent(points, d => d.x);
        const yExtent = d3.extent(points, d => d.y);
        const xScale = d3.scaleLinear()
            .domain([xExtent[0], xExtent[1]])
            .range([50, width - 50]);
        const yScale = d3.scaleLinear()
            .domain([yExtent[0], yExtent[1]])
            .range([height - 50, 50]);
        
        // Draw points as circles, colored by cluster
        svg.selectAll('circle')
            .data(points)
            .enter()
            .append('circle')
            .attr('cx', d => xScale(d.x))
            .attr('cy', d => yScale(d.y))
            .attr('r', 5)
            .attr('fill', d => clusterColors(d.cluster))
            .attr('stroke', 'black')
            .attr('stroke-width', 0.5)
            .attr('opacity', 0.8)
            .on('click', (event, d) => onPointClick(d));
        
        // --- Legend: show dominant label for each cluster ---
        const uniqueClusters = [...new Set(points.map(p => p.cluster))];
        const legendGroup = svg.append('g')
            .attr('transform', `translate(${width - 220}, 20)`);
        
        uniqueClusters.forEach((cluster, i) => {
            const color = clusterColors(cluster);
            const yPos = i * 20;
            
            // Colored rectangles
            legendGroup.append('rect')
                .attr('x', 0)
                .attr('y', yPos)
                .attr('width', 12)
                .attr('height', 12)
                .attr('fill', color);
            
            // Build label text: use the first top label's className if available
            let legendText = ``;
            if (clusterLabels[cluster] && clusterLabels[cluster].length > 0) {
                const topLabels = clusterLabels[cluster];
                console.log(topLabels)
                const labelsStr = topLabels[0]?.className || '';
                legendText += `${labelsStr}`;
            }
            
            legendGroup.append('text')
                .attr('x', 18)
                .attr('y', yPos + 10)
                .text(legendText)
                .style('font-size', '10px')
                .style('fill', '#333')
                .style('font-family', 'sans-serif');
        });
        
    }, [points, clusterLabels]);
    
    return <svg ref={svgRef} width="100%" height="600" style={{ backgroundColor: '#f9f9f9' }} />;
};

export default EmbeddingHeatmap;