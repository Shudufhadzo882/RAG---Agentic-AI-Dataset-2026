// Global Dashboard State
let dashboardState = {
    totalQueries: 0,
    accumulatedCost: 0.0,
    accumulatedLatency: 0.0,
    mode: "simulated",
    theme: "dark",
    charts: {}
};

// Initialize Dashboard
document.addEventListener("DOMContentLoaded", async () => {
    // Register Lucide Icons
    if (window.lucide) {
        window.lucide.createIcons();
    }
    
    // Theme setup
    setupTheme();
    
    // Setup tabs
    setupTabs();
    
    // Event listeners
    setupEventListeners();
    
    // Load initial data
    await refreshSystemMode();
    await loadDataSummary();
    
    // Initialize charts
    initCharts();
});

// Theme Management
function setupTheme() {
    const themeToggleBtn = document.getElementById("themeToggleBtn");
    const themeIcon = document.getElementById("themeIcon");
    const htmlEl = document.documentElement;
    
    // Default to dark mode
    htmlEl.classList.add("dark");
    dashboardState.theme = "dark";
    
    themeToggleBtn.addEventListener("click", () => {
        if (htmlEl.classList.contains("dark")) {
            htmlEl.classList.remove("dark");
            themeIcon.setAttribute("data-lucide", "sun");
            dashboardState.theme = "light";
        } else {
            htmlEl.classList.add("dark");
            themeIcon.setAttribute("data-lucide", "moon");
            dashboardState.theme = "dark";
        }
        if (window.lucide) {
            window.lucide.createIcons();
        }
        // Redraw charts with correct text colors
        updateChartThemes();
    });
}

// Tab Controls
function setupTabs() {
    const tabButtons = document.querySelectorAll(".tab-btn");
    
    tabButtons.forEach(btn => {
        btn.addEventListener("click", () => {
            const tabId = btn.getAttribute("data-tab");
            const parent = btn.closest(".panel-card");
            
            // Toggle active buttons in this panel
            parent.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
            btn.classList.add("active");
            
            // Toggle active tab content in this panel
            parent.querySelectorAll(".tab-content").forEach(content => {
                content.classList.remove("active");
            });
            parent.querySelector(`#${tabId}`).classList.add("active");
            
            // Resize charts if they became visible
            setTimeout(() => {
                Object.values(dashboardState.charts).forEach(chart => {
                    if (chart) chart.resize();
                });
            }, 50);
        });
    });
}

// Event Listeners
function setupEventListeners() {
    // Mode Selection and Modals
    const toggleModeBtn = document.getElementById("toggleModeBtn");
    const apiKeyModal = document.getElementById("apiKeyModal");
    const closeModalBtn = document.getElementById("closeModalBtn");
    const cancelModalBtn = document.getElementById("cancelModalBtn");
    const saveApiKeyBtn = document.getElementById("saveApiKeyBtn");
    const apiKeyInput = document.getElementById("apiKeyInput");
    
    toggleModeBtn.addEventListener("click", () => {
        if (dashboardState.mode === "simulated") {
            // Open modal to configure Gemini key
            apiKeyModal.classList.remove("hidden");
            apiKeyInput.focus();
        } else {
            // Disable Real LLM (switch back to simulation)
            toggleSystemMode(false);
        }
    });
    
    const hideModal = () => {
        apiKeyModal.classList.add("hidden");
        apiKeyInput.value = "";
    };
    
    closeModalBtn.addEventListener("click", hideModal);
    cancelModalBtn.addEventListener("click", hideModal);
    
    saveApiKeyBtn.addEventListener("click", async () => {
        const key = apiKeyInput.value.trim();
        if (!key) {
            alert("Please enter a valid API key.");
            return;
        }
        await toggleSystemMode(true, key);
        hideModal();
    });
    
    // Context Mode Form visibility
    const retrievalModeSelect = document.getElementById("retrievalModeSelect");
    const providedContextGroup = document.getElementById("providedContextGroup");
    
    retrievalModeSelect.addEventListener("change", () => {
        if (retrievalModeSelect.value === "provided") {
            providedContextGroup.classList.remove("hidden");
        } else {
            providedContextGroup.classList.add("hidden");
        }
    });
    
    // Query Submit
    const queryForm = document.getElementById("queryForm");
    queryForm.addEventListener("submit", handleQuerySubmit);
    
    // Benchmark Run
    const runEvalBtn = document.getElementById("runEvalBtn");
    runEvalBtn.addEventListener("click", handleEvalRun);
}

// Refresh active mode
async function refreshSystemMode() {
    try {
        const res = await fetch("/api/mode");
        const data = await res.json();
        updateSystemModeUI(data.mode);
    } catch (e) {
        console.error("Error fetching mode:", e);
    }
}

function updateSystemModeUI(mode) {
    dashboardState.mode = mode;
    const badge = document.getElementById("systemModeBadge");
    const toggleBtn = document.getElementById("toggleModeBtn");
    const toggleBtnText = toggleBtn.querySelector("span");
    const toggleBtnIcon = toggleBtn.querySelector("i");
    
    if (mode === "real") {
        badge.innerText = "Real LLM";
        badge.className = "badge badge-real";
        toggleBtnText.innerText = "Use Local Sim";
        toggleBtn.classList.remove("btn-secondary");
        toggleBtn.classList.add("btn-primary");
        if (toggleBtnIcon) toggleBtnIcon.setAttribute("data-lucide", "sparkles");
    } else {
        badge.innerText = "Simulated";
        badge.className = "badge badge-sim";
        toggleBtnText.innerText = "Use Real LLM";
        toggleBtn.classList.remove("btn-primary");
        toggleBtn.classList.add("btn-secondary");
        if (toggleBtnIcon) toggleBtnIcon.setAttribute("data-lucide", "cpu");
    }
    if (window.lucide) {
        window.lucide.createIcons();
    }
}

async function toggleSystemMode(enableReal, apiKey = null) {
    try {
        const payload = { enable_real: enableReal };
        if (apiKey) payload.api_key = apiKey;
        
        const res = await fetch("/api/toggle-mode", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload)
        });
        const data = await res.json();
        updateSystemModeUI(data.mode);
    } catch (e) {
        console.error("Error toggling mode:", e);
        alert("Failed to toggle system execution mode.");
    }
}

// Fetch Corpus Stats
async function loadDataSummary() {
    try {
        const res = await fetch("/api/data-summary");
        const data = await res.json();
        if (data.error) return;
        
        // Populate stats tab
        document.getElementById("summaryTotalRecords").innerText = data.total_records.toLocaleString();
        document.getElementById("summaryUniqueContexts").innerText = data.unique_contexts.toLocaleString();
        document.getElementById("summaryAnswerable").innerText = data.answerable_queries.toLocaleString();
        document.getElementById("summaryUnanswerable").innerText = data.unanswerable_queries.toLocaleString();
        
        // Draw Corpus Pie Chart
        drawCorpusPie(data.answerable_queries, data.unanswerable_queries);
    } catch (e) {
        console.error("Error fetching summary:", e);
    }
}

// Submit single RAG query
async function handleQuerySubmit(e) {
    e.preventDefault();
    const queryInput = document.getElementById("userQueryInput");
    const retrievalMode = document.getElementById("retrievalModeSelect").value;
    const providedContext = document.getElementById("providedContextInput").value;
    const submitBtn = document.getElementById("submitQueryBtn");
    
    const queryText = queryInput.value.trim();
    if (!queryText) return;
    
    // Disable inputs
    queryInput.disabled = true;
    submitBtn.disabled = true;
    submitBtn.innerHTML = `<i data-lucide="loader" class="animate-pulse"></i> <span>Processing...</span>`;
    if (window.lucide) window.lucide.createIcons();
    
    // Set UI Console to loading state
    const consoleEmpty = document.querySelector(".console-empty");
    const consoleLogs = document.getElementById("consoleLogs");
    const stepsContainer = document.getElementById("consoleStepsContainer");
    const contextBox = document.getElementById("consoleContextBox");
    const answerBox = document.getElementById("consoleAnswerBox");
    
    consoleEmpty.classList.add("hidden");
    consoleLogs.classList.remove("hidden");
    contextBox.classList.add("hidden");
    answerBox.classList.add("hidden");
    
    stepsContainer.innerHTML = `
        <div class="step-item success">
            <div class="step-header">
                <span>RAG Query Orchestrator</span>
                <span class="font-mono">In Progress</span>
            </div>
            <div class="step-reasoning">Parsing query tokens and preparing context indexing search vectors...</div>
            <div class="step-decision">Query: "${queryText}"</div>
        </div>
    `;
    
    document.getElementById("consoleDuration").innerText = "0.00s";
    
    const startTime = performance.now();
    let timer = setInterval(() => {
        const elapsed = (performance.now() - startTime) / 1000;
        document.getElementById("consoleDuration").innerText = elapsed.toFixed(2) + "s";
    }, 50);

    try {
        const res = await fetch("/api/query", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                query: queryText,
                retrieval_mode: retrievalMode,
                provided_context: retrievalMode === "provided" ? providedContext : null
            })
        });
        
        clearInterval(timer);
        
        if (!res.ok) {
            throw new Error(await res.text());
        }
        
        const data = await res.json();
        
        // Show Context used if Vector Mode
        if (retrievalMode === "retrieved") {
            contextBox.classList.remove("hidden");
            document.getElementById("consoleContextText").innerText = data.context;
        }
        
        // Populate KPI Cards & local state
        dashboardState.totalQueries++;
        dashboardState.accumulatedCost += data.metrics.cost_usd;
        dashboardState.accumulatedLatency += data.metrics.latency_seconds;
        
        updateKPICards();
        
        // Animate step logs
        stepsContainer.innerHTML = "";
        
        // We will insert each step one by one to create a cool animated sequence
        let stepIndex = 0;
        
        function renderNextStep() {
            if (stepIndex < data.steps.length) {
                const step = data.steps[stepIndex];
                const stepEl = document.createElement("div");
                stepEl.className = `step-item ${step.status}`;
                stepEl.innerHTML = `
                    <div class="step-header">
                        <span>${step.name}</span>
                        <span class="font-mono">${step.latency > 0 ? step.latency + 's' : ''}</span>
                    </div>
                    <div class="step-reasoning">${step.reasoning}</div>
                    <div class="step-decision">${step.decision}</div>
                `;
                stepsContainer.appendChild(stepEl);
                stepIndex++;
                setTimeout(renderNextStep, 350); // animate delay
            } else {
                // Done rendering steps, render answer box
                answerBox.classList.remove("hidden");
                document.getElementById("consoleAnswerText").innerText = data.answer;
                
                // Refresh latency charts
                updatePerformanceCharts(data.metrics.latency_seconds, data.metrics.cost_usd);
            }
        }
        
        renderNextStep();
        
    } catch (e) {
        clearInterval(timer);
        console.error("Error executing query:", e);
        stepsContainer.innerHTML += `
            <div class="step-item error">
                <div class="step-header">
                    <span>System Error</span>
                </div>
                <div class="step-reasoning">Failed to resolve RAG pipeline. Detail: ${e.message}</div>
                <div class="step-decision">Execution Terminated</div>
            </div>
        `;
    } finally {
        // Re-enable inputs
        queryInput.disabled = false;
        submitBtn.disabled = false;
        submitBtn.innerHTML = `<i data-lucide="send"></i> <span>Submit Query</span>`;
        if (window.lucide) window.lucide.createIcons();
    }
}

// Run Evaluation Batch Benchmark
async function handleEvalRun() {
    const sampleSize = parseInt(document.getElementById("evalSampleSize").value);
    const runBtn = document.getElementById("runEvalBtn");
    const progressBox = document.getElementById("evalProgressBox");
    const progressBar = document.getElementById("evalProgressBar");
    const progressPercent = document.getElementById("evalProgressPercent");
    const evalEmptyState = document.getElementById("evalEmptyState");
    const evalSummaryResults = document.getElementById("evalSummaryResults");
    
    // Update button loading
    runBtn.disabled = true;
    runBtn.innerHTML = `<i data-lucide="loader" class="animate-pulse"></i> <span>Benchmarking...</span>`;
    if (window.lucide) window.lucide.createIcons();
    
    evalEmptyState.classList.add("hidden");
    evalSummaryResults.classList.add("hidden");
    progressBox.classList.remove("hidden");
    progressBar.style.width = "0%";
    progressPercent.innerText = "0%";
    
    // Animate fake progress to make it look smooth (since the backend executes instantly or in < 2 seconds)
    let progress = 0;
    const progressInterval = setInterval(() => {
        if (progress < 90) {
            progress += Math.floor(Math.random() * 8) + 2;
            progressBar.style.width = `${progress}%`;
            progressPercent.innerText = `${progress}%`;
        }
    }, 150);
    
    try {
        const res = await fetch("/api/evaluate", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ sample_size: sampleSize })
        });
        
        clearInterval(progressInterval);
        
        if (!res.ok) {
            throw new Error(await res.text());
        }
        
        const data = await res.json();
        
        // Full progress
        progressBar.style.width = "100%";
        progressPercent.innerText = "100%";
        
        setTimeout(() => {
            progressBox.classList.add("hidden");
            evalSummaryResults.classList.remove("hidden");
            
            // Update Evaluation KPIs
            document.getElementById("evalAccuracy").innerText = (data.routing_accuracy * 100).toFixed(1) + "%";
            document.getElementById("evalF1").innerText = data.routing_f1.toFixed(3);
            document.getElementById("evalHallucination").innerText = (data.hallucination_rate * 100).toFixed(1) + "%";
            
            // Update top KPIs also
            document.getElementById("kpiRouterF1").innerText = (data.routing_f1 * 100).toFixed(1) + "%";
            
            // Render Confusion Matrix
            drawConfusionMatrix(data.results);
            
            // Populate table logs
            const tbody = document.getElementById("evalResultsTableBody");
            tbody.innerHTML = "";
            
            data.results.forEach((row, i) => {
                const tr = document.createElement("tr");
                const isCorrect = row.true_unanswerable === row.predicted_unanswerable;
                
                tr.innerHTML = `
                    <td title="${row.query}">${row.query}</td>
                    <td>${row.true_unanswerable ? 'Unanswerable' : 'Answerable'}</td>
                    <td>${row.predicted_unanswerable ? 'Unanswerable' : 'Answered'}</td>
                    <td>
                        <span class="status-badge ${isCorrect ? 'status-correct' : 'status-incorrect'}">
                            ${isCorrect ? 'Match' : 'Mismatch'}
                        </span>
                    </td>
                `;
                
                // Allow clicking table row to populate sandbox query
                tr.addEventListener("click", () => {
                    document.getElementById("userQueryInput").value = row.query;
                    // Switch tab to "Ask Agent"
                    document.querySelector('.tab-btn[data-tab="ask-agent-tab"]').click();
                });
                
                tbody.appendChild(tr);
            });
            
            // Update MLOps precision/recall charts
            drawRouterPerformanceBar(data.routing_precision, data.routing_recall, data.routing_f1);
            
        }, 300);
        
    } catch (e) {
        clearInterval(progressInterval);
        console.error("Evaluation failed:", e);
        alert("Evaluation benchmark run failed: " + e.message);
        progressBox.classList.add("hidden");
        evalEmptyState.classList.remove("hidden");
    } finally {
        runBtn.disabled = false;
        runBtn.innerHTML = `<i data-lucide="play-circle"></i> <span>Run Benchmark</span>`;
        if (window.lucide) window.lucide.createIcons();
    }
}

// Update Top KPI Cards
function updateKPICards() {
    document.getElementById("kpiTotalQueries").innerText = dashboardState.totalQueries;
    document.getElementById("kpiTotalCost").innerText = "$" + dashboardState.accumulatedCost.toFixed(5);
    
    const avgLat = dashboardState.totalQueries > 0 
        ? Math.round((dashboardState.accumulatedLatency / dashboardState.totalQueries) * 1000)
        : 0;
    document.getElementById("kpiAvgLatency").innerText = avgLat + "ms";
}

// Chart Initializations (Apache ECharts)
let latencyCostData = {
    timestamps: [],
    latencies: [],
    costs: []
};

function initCharts() {
    // 1. Latency & Cost performance
    const latencyEl = document.getElementById("latencyCostChart");
    if (latencyEl) {
        dashboardState.charts.latency = echarts.init(latencyEl);
        drawLatencyCostChart();
    }
    
    // 2. Precision & Recall bar
    const routerEl = document.getElementById("routerMetricsChart");
    if (routerEl) {
        dashboardState.charts.router = echarts.init(routerEl);
        drawRouterPerformanceBar(0.885, 0.921, 0.902); // Initial baseline values
    }
}

function updateChartThemes() {
    Object.values(dashboardState.charts).forEach(chart => {
        if (chart) {
            chart.dispose();
        }
    });
    initCharts();
    loadDataSummary(); // redraws the pie chart
}

function drawLatencyCostChart() {
    const isDark = dashboardState.theme === "dark";
    const textStyleColor = isDark ? "#fafafa" : "#09090b";
    const gridLineColor = isDark ? "#1e1e24" : "#e4e4e7";
    
    // Generate simulated initial query timestamps if empty
    if (latencyCostData.timestamps.length === 0) {
        for (let i = 1; i <= 8; i++) {
            latencyCostData.timestamps.push(`Q${i}`);
            latencyCostData.latencies.push(parseFloat((Math.random() * 0.4 + 0.2).toFixed(3)));
            latencyCostData.costs.push(parseFloat((Math.random() * 0.00004 + 0.00003).toFixed(5)));
        }
    }
    
    const option = {
        tooltip: {
            trigger: 'axis',
            backgroundColor: isDark ? '#0c0c0f' : '#ffffff',
            borderColor: isDark ? '#1e1e24' : '#e4e4e7',
            textStyle: { color: textStyleColor }
        },
        grid: {
            top: '15%',
            left: '3%',
            right: '4%',
            bottom: '3%',
            containLabel: true
        },
        xAxis: {
            type: 'category',
            data: latencyCostData.timestamps,
            axisLabel: { color: textStyleColor, fontFamily: "DM Sans" },
            axisLine: { lineStyle: { color: gridLineColor } }
        },
        yAxis: [
            {
                type: 'value',
                name: 'Latency (s)',
                nameTextStyle: { color: textStyleColor },
                axisLabel: { color: textStyleColor },
                splitLine: { lineStyle: { color: gridLineColor } }
            },
            {
                type: 'value',
                name: 'Cost ($)',
                nameTextStyle: { color: textStyleColor },
                axisLabel: { color: textStyleColor },
                splitLine: { show: false }
            }
        ],
        series: [
            {
                name: 'Latency',
                type: 'line',
                data: latencyCostData.latencies,
                smooth: true,
                lineStyle: { width: 3, color: '#3b82f6' },
                itemStyle: { color: '#3b82f6' }
            },
            {
                name: 'Cost',
                type: 'bar',
                yAxisIndex: 1,
                data: latencyCostData.costs,
                itemStyle: { color: 'rgba(239, 68, 68, 0.7)', borderRadius: [4, 4, 0, 0] }
            }
        ]
    };
    
    dashboardState.charts.latency.setOption(option);
}

function updatePerformanceCharts(newLatency, newCost) {
    const count = latencyCostData.timestamps.length + 1;
    latencyCostData.timestamps.push(`Q${count}`);
    latencyCostData.latencies.push(newLatency);
    latencyCostData.costs.push(newCost);
    
    // Keep max 15 points
    if (latencyCostData.timestamps.length > 15) {
        latencyCostData.timestamps.shift();
        latencyCostData.latencies.shift();
        latencyCostData.costs.shift();
    }
    
    drawLatencyCostChart();
}

function drawRouterPerformanceBar(precision, recall, f1) {
    const isDark = dashboardState.theme === "dark";
    const textStyleColor = isDark ? "#fafafa" : "#09090b";
    const gridLineColor = isDark ? "#1e1e24" : "#e4e4e7";
    
    const option = {
        grid: {
            top: '10%',
            left: '3%',
            right: '4%',
            bottom: '3%',
            containLabel: true
        },
        xAxis: {
            type: 'category',
            data: ['Precision', 'Recall', 'F1-Score'],
            axisLabel: { color: textStyleColor, fontFamily: "DM Sans" },
            axisLine: { lineStyle: { color: gridLineColor } }
        },
        yAxis: {
            type: 'value',
            min: 0,
            max: 1.0,
            axisLabel: { color: textStyleColor },
            splitLine: { lineStyle: { color: gridLineColor } }
        },
        series: [{
            data: [
                { value: precision, itemStyle: { color: '#3b82f6' } },
                { value: recall, itemStyle: { color: '#10b981' } },
                { value: f1, itemStyle: { color: '#8b5cf6' } }
            ],
            type: 'bar',
            barWidth: '50%',
            label: {
                show: true,
                position: 'top',
                formatter: (params) => (params.value * 100).toFixed(1) + '%',
                textStyle: { color: textStyleColor, fontWeight: 'bold' }
            },
            itemStyle: {
                borderRadius: [6, 6, 0, 0]
            }
        }]
    };
    
    dashboardState.charts.router.setOption(option);
}

function drawCorpusPie(answerable, unanswerable) {
    const corpusEl = document.getElementById("datasetDistributionChart");
    if (!corpusEl) return;
    
    const isDark = dashboardState.theme === "dark";
    const textStyleColor = isDark ? "#fafafa" : "#09090b";
    
    dashboardState.charts.corpus = echarts.init(corpusEl);
    
    const option = {
        tooltip: {
            trigger: 'item',
            backgroundColor: isDark ? '#0c0c0f' : '#ffffff',
            borderColor: isDark ? '#1e1e24' : '#e4e4e7',
            textStyle: { color: textStyleColor }
        },
        legend: {
            bottom: '0%',
            left: 'center',
            textStyle: { color: textStyleColor }
        },
        series: [
            {
                name: 'SQuAD v2 Queries',
                type: 'pie',
                radius: ['40%', '70%'],
                avoidLabelOverlap: false,
                itemStyle: {
                    borderRadius: 8,
                    borderColor: isDark ? '#09090b' : '#fafafa',
                    borderWidth: 2
                },
                label: {
                    show: false,
                    position: 'center'
                },
                emphasis: {
                    label: {
                        show: true,
                        fontSize: '14',
                        fontWeight: 'bold',
                        color: textStyleColor
                    }
                },
                labelLine: {
                    show: false
                },
                data: [
                    { value: answerable, name: 'Answerable (Positive Grounded)', itemStyle: { color: '#10b981' } },
                    { value: unanswerable, name: 'Unanswerable (Designed Negative)', itemStyle: { color: '#ef4444' } }
                ]
            }
        ]
    };
    
    dashboardState.charts.corpus.setOption(option);
}

function drawConfusionMatrix(results) {
    const matrixEl = document.getElementById("confusionMatrixChart");
    if (!matrixEl) return;
    
    const isDark = dashboardState.theme === "dark";
    const textStyleColor = isDark ? "#fafafa" : "#09090b";
    
    dashboardState.charts.matrix = echarts.init(matrixEl);
    
    // Count matrix cells
    // target represents True Unanswerable: True/False
    // prediction represents Predicted Unanswerable: True/False
    let tp = 0, fp = 0, tn = 0, fn = 0;
    
    results.forEach(row => {
        if (row.true_unanswerable && row.predicted_unanswerable) tp++;
        else if (!row.true_unanswerable && row.predicted_unanswerable) fp++;
        else if (!row.true_unanswerable && !row.predicted_unanswerable) tn++;
        else if (row.true_unanswerable && !row.predicted_unanswerable) fn++;
    });
    
    const data = [
        [0, 0, tn], // Actual Ans, Pred Ans (True Negative)
        [1, 0, fn], // Actual Unans, Pred Ans (False Negative)
        [0, 1, fp], // Actual Ans, Pred Unans (False Positive)
        [1, 1, tp]  // Actual Unans, Pred Unans (True Positive)
    ];
    
    const option = {
        tooltip: {
            position: 'top',
            backgroundColor: isDark ? '#0c0c0f' : '#ffffff',
            borderColor: isDark ? '#1e1e24' : '#e4e4e7',
            textStyle: { color: textStyleColor }
        },
        grid: {
            top: '10%',
            bottom: '22%',
            left: '25%',
            right: '5%'
        },
        xAxis: {
            type: 'category',
            data: ['Pred Ans', 'Pred Unans'],
            splitArea: { show: true },
            axisLabel: { color: textStyleColor, fontFamily: "DM Sans" },
            axisLine: { show: false }
        },
        yAxis: {
            type: 'category',
            data: ['Actual Ans', 'Actual Unans'],
            splitArea: { show: true },
            axisLabel: { color: textStyleColor, fontFamily: "DM Sans" },
            axisLine: { show: false }
        },
        visualMap: {
            min: 0,
            max: Math.max(tp, fp, tn, fn, 1),
            calculable: true,
            orient: 'horizontal',
            left: 'center',
            bottom: '0%',
            show: false,
            inRange: {
                color: isDark 
                    ? ['rgba(59, 130, 246, 0.15)', 'rgba(59, 130, 246, 0.8)']
                    : ['rgba(37, 99, 235, 0.1)', 'rgba(37, 99, 235, 0.8)']
            }
        },
        series: [{
            name: 'Matrix Counts',
            type: 'heatmap',
            data: data,
            label: {
                show: true,
                formatter: (p) => p.data[2],
                textStyle: { color: '#ffffff', fontWeight: 'bold', fontSize: 14 }
            },
            emphasis: {
                itemStyle: {
                    shadowBlur: 10,
                    shadowColor: 'rgba(0, 0, 0, 0.5)'
                }
            }
        }]
    };
    
    dashboardState.charts.matrix.setOption(option);
}

// Window resizing
window.addEventListener("resize", () => {
    Object.values(dashboardState.charts).forEach(chart => {
        if (chart) chart.resize();
    });
});
