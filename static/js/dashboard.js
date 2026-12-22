
const gridElement = document.getElementById("fire-grid");

const burningElement = document.getElementById("burning");
const burnedElement = document.getElementById("burned");
const stepElement = document.getElementById("step");
const statusElement = document.getElementById("simulation-status");
const activityElement = document.getElementById("activity");

const startButton = document.getElementById("start-btn");
const stepButton = document.getElementById("step-btn");
const autoButton = document.getElementById("auto-btn");
const resetButton = document.getElementById("reset-btn");

let autoInterval = null;
let running = false;
let stepInProgress = false;
let historyData = [];
let windSpeedUnit = "km/h";

// Create 4096 grid cells
function createGrid() {
    gridElement.innerHTML = "";

    for (let i = 0; i < 4096; i++) {
        const cell = document.createElement("div");
        cell.className = "cell";

        const row = Math.floor(i / 64);
        const col = i % 64;

        cell.dataset.row = row;
        cell.dataset.col = col;

        cell.addEventListener("click", () => {
            inspectCell(row, col);
        });

        gridElement.appendChild(cell);
    }
}

// Display fire grid
function renderGrid(fireGrid) {
    const cells = gridElement.children;

    for (let row = 0; row < 64; row++) {
        for (let col = 0; col < 64; col++) {
            const index = row * 64 + col;

            cells[index].className =
                fireGrid[row][col] === 1
                    ? "cell burning"
                    : "cell";
        }
    }
}

// Update simulation statistics
function updateStatistics(stats) {
    burningElement.textContent = stats.burning_cells;

    burnedElement.textContent =
        Number(stats.burned_percentage).toFixed(2) + "%";

    stepElement.textContent = stats.time_step;

    statusElement.textContent =
        stats.time_step > 0 ? "SIMULATING" : "READY";
}

// API request helper
async function apiRequest(endpoint, method = "GET", body = null) {
    const options = {
        method,
        headers: {
            "Content-Type": "application/json"
        }
    };

    if (body !== null) {
        options.body = JSON.stringify(body);
    }

    const response = await fetch(endpoint, options);

    if (!response.ok) {
        let message = `Server error: ${response.status}`;

        try {
            const errorData = await response.json();
            if (errorData.error) message = errorData.error;
        } catch (_) {}

        throw new Error(message);
    }

    return await response.json();
}

// Update environmental monitoring
async function loadEnvironment() {
    try {
        const data = await apiRequest("/api/environment");
        const averages = data.averages;

        windSpeedUnit = data.wind_speed_unit || "km/h";

        document.getElementById("env-temperature").textContent =
            Number(averages.temperature).toFixed(2) + " °C";

        document.getElementById("env-humidity").textContent =
            Number(averages.humidity).toFixed(2) + " %";

        document.getElementById("env-wind").textContent =
            Number(averages.wind_speed).toFixed(2) + " " + windSpeedUnit;

        document.getElementById("env-vegetation").textContent =
            Number(averages.vegetation_density).toFixed(2) + " %";

        document.getElementById("env-moisture").textContent =
            Number(averages.fuel_moisture).toFixed(2) + " %";

        document.getElementById("env-slope").textContent =
            Number(averages.slope).toFixed(2) + "°";

        // Use the backend's recommended ignition coordinates.
        if (data.default_ignition) {
            document.getElementById("ignition-row").value =
                data.default_ignition.row;

            document.getElementById("ignition-col").value =
                data.default_ignition.col;
        }

        // Display the active dataset source if the HTML has this element.
        const sourceElement = document.getElementById("data-source");

        if (sourceElement) {
            sourceElement.textContent = data.data_source;
        }

    } catch (error) {
        console.error("Environment loading failed:", error);
    }
}

// Load and display risk analysis
async function loadRiskMap() {
    try {
        const data = await apiRequest("/api/risk-map");

        const counts = {
            LOW: 0,
            MODERATE: 0,
            HIGH: 0,
            EXTREME: 0
        };

        data.forEach(cell => {
            if (Object.prototype.hasOwnProperty.call(counts, cell.level)) {
                counts[cell.level]++;
            }
        });

        document.getElementById("risk-low").textContent = counts.LOW;
        document.getElementById("risk-moderate").textContent = counts.MODERATE;
        document.getElementById("risk-high").textContent = counts.HIGH;
        document.getElementById("risk-extreme").textContent = counts.EXTREME;

    } catch (error) {
        console.error("Risk map loading failed:", error);
    }
}

// Inspect individual grid cell
async function inspectCell(row, col) {
    try {
        const cell = await apiRequest(`/api/cell/${row}/${col}`);

        const details = document.getElementById("cell-details");

        const display = value =>
            value === null || value === undefined
                ? "Not available"
                : Number.isFinite(Number(value))
                    ? Number(value).toFixed(2)
                    : value;

        details.innerHTML = `
            <div class="cell-info-row">
                <strong>Cell ID</strong>
                <span>${cell.cell_id ?? "Not available"}</span>
            </div>

            <div class="cell-info-row">
                <strong>Grid Position</strong>
                <span>Row ${cell.row}, Column ${cell.col}</span>
            </div>

            <div class="cell-info-row">
                <strong>Temperature</strong>
                <span>${display(cell.temperature)} °C</span>
            </div>

            <div class="cell-info-row">
                <strong>Humidity</strong>
                <span>${display(cell.humidity)} %</span>
            </div>

            <div class="cell-info-row">
                <strong>Wind Speed</strong>
                <span>${display(cell.wind_speed)} ${windSpeedUnit}</span>
            </div>

            <div class="cell-info-row">
                <strong>Vegetation / Fuel Proxy</strong>
                <span>${display(cell.vegetation_density)} %</span>
            </div>

            <div class="cell-info-row">
                <strong>Fuel Moisture</strong>
                <span>${display(cell.fuel_moisture)} %</span>
            </div>

            <div class="cell-info-row">
                <strong>Slope</strong>
                <span>${display(cell.slope)}°</span>
            </div>

            <div class="cell-info-row">
                <strong>Risk Score</strong>
                <span>${display(cell.risk_score)}/100</span>
            </div>

            <div class="cell-info-row">
                <strong>Risk Level</strong>
                <span>${cell.risk_level ?? "Not available"}</span>
            </div>

            <div class="cell-info-row">
                <strong>Fire Status</strong>
                <span>${cell.burning ? "BURNING" : "NOT BURNING"}</span>
            </div>
        `;

    } catch (error) {
        document.getElementById("cell-details").textContent =
            "Unable to inspect this cell: " + error.message;
    }
}

// Draw simulation history chart
function drawHistoryChart() {
    const canvas = document.getElementById("history-chart");

    if (!canvas) return;

    const ctx = canvas.getContext("2d");

    const width = canvas.clientWidth || 500;
    const height = 220;
    const ratio = window.devicePixelRatio || 1;

    canvas.width = width * ratio;
    canvas.height = height * ratio;

    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const padding = 35;
    const chartWidth = width - padding * 2;
    const chartHeight = height - padding * 2;

    ctx.font = "12px Arial";
    ctx.fillStyle = "#999";
    ctx.strokeStyle = "#555";
    ctx.lineWidth = 1;

    ctx.beginPath();
    ctx.moveTo(padding, padding);
    ctx.lineTo(padding, height - padding);
    ctx.lineTo(width - padding, height - padding);
    ctx.stroke();

    if (historyData.length === 0) {
        ctx.fillText(
            "Start simulation to view history",
            padding,
            height / 2
        );
        return;
    }

    const values = historyData.map(item =>
        Number(item.burning_cells) || 0
    );

    const maxValue = Math.max(1, ...values);

    ctx.fillStyle = "#999";
    ctx.fillText("Burning cells", padding, 15);
    ctx.fillText("0", 8, height - padding + 4);
    ctx.fillText(String(maxValue), 5, padding + 4);

    ctx.strokeStyle = "#ff5722";
    ctx.lineWidth = 2;
    ctx.beginPath();

    values.forEach((value, index) => {
        const x = padding +
            (values.length === 1
                ? 0
                : index / (values.length - 1) * chartWidth);

        const y = height - padding -
            (value / maxValue) * chartHeight;

        if (index === 0) {
            ctx.moveTo(x, y);
        } else {
            ctx.lineTo(x, y);
        }
    });

    ctx.stroke();

    ctx.fillStyle = "#ff5722";

    values.forEach((value, index) => {
        const x = padding +
            (values.length === 1
                ? 0
                : index / (values.length - 1) * chartWidth);

        const y = height - padding -
            (value / maxValue) * chartHeight;

        ctx.beginPath();
        ctx.arc(x, y, 3, 0, Math.PI * 2);
        ctx.fill();
    });
}

// Load simulation history
async function loadHistory() {
    try {
        historyData = await apiRequest("/api/history");
        drawHistoryChart();
    } catch (error) {
        console.error("History loading failed:", error);
    }
}

// Compare initial and current simulation
async function loadComparison() {
    try {
        const data = await apiRequest("/api/compare");

        document.getElementById("compare-initial").textContent =
            data.initial_burning_cells;

        document.getElementById("compare-current").textContent =
            data.current_burning_cells;

        document.getElementById("compare-additional").textContent =
            data.additional_burning_cells;

    } catch (error) {
        console.error("Comparison loading failed:", error);
    }
}

// Refresh advanced dashboard features
async function refreshAdvancedDashboard() {
    await Promise.all([
        loadHistory(),
        loadComparison()
    ]);
}

// Start simulation
async function startSimulation() {
    stopAutoRun();

    const row = Number(document.getElementById("ignition-row").value);
    const col = Number(document.getElementById("ignition-col").value);

    if (
        !Number.isInteger(row) ||
        !Number.isInteger(col) ||
        row < 0 || row > 63 ||
        col < 0 || col > 63
    ) {
        alert("Enter valid coordinates between 0 and 63.");
        return;
    }

    try {
        const data = await apiRequest(
            "/api/start",
            "POST",
            { row, col }
        );

        renderGrid(data.fire_grid);
        updateStatistics(data.statistics);

        running = true;
        statusElement.textContent = "RUNNING";

        activityElement.textContent =
            `Fire initiated at Row ${row}, Column ${col}.`;

        await refreshAdvancedDashboard();

    } catch (error) {
        activityElement.textContent = error.message;
    }
}

// Execute one simulation step
async function nextStep() {
    if (!running) {
        activityElement.textContent = "Start the simulation first.";
        return;
    }

    if (stepInProgress) return;

    stepInProgress = true;

    try {
        const data = await apiRequest("/api/step", "POST");

        renderGrid(data.fire_grid);
        updateStatistics(data.statistics);

        activityElement.textContent =
            `Simulation step ${data.statistics.time_step} completed. ` +
            `${data.statistics.burning_cells} burning cells detected.`;

        await refreshAdvancedDashboard();

    } catch (error) {
        stopAutoRun();
        activityElement.textContent = error.message;

    } finally {
        stepInProgress = false;
    }
}

// Automatic simulation
function startAutoRun() {
    if (!running || autoInterval !== null) return;

    autoButton.textContent = "⏸ PAUSE AUTO RUN";

    autoInterval = setInterval(async () => {
        if (autoInterval === null) return;
        await nextStep();
    }, 1200);
}

// Pause automatic simulation
function stopAutoRun() {
    if (autoInterval !== null) {
        clearInterval(autoInterval);
        autoInterval = null;
    }

    autoButton.textContent = "▶ RESUME AUTO RUN";
}

// Reset simulation
async function resetSimulation() {
    stopAutoRun();

    try {
        const data = await apiRequest("/api/reset", "POST");

        running = false;
        historyData = [];

        renderGrid(data.fire_grid);
        updateStatistics(data.statistics);

        statusElement.textContent = "READY";
        activityElement.textContent = "Simulation reset successfully.";

        await refreshAdvancedDashboard();

    } catch (error) {
        activityElement.textContent = error.message;
    }
}

// Download CSV report
function downloadReport() {
    window.location.href = "/api/report";
}

// Button events
startButton.addEventListener("click", startSimulation);
stepButton.addEventListener("click", nextStep);

autoButton.addEventListener("click", () => {
    if (autoInterval !== null) {
        stopAutoRun();
    } else {
        startAutoRun();
    }
});

resetButton.addEventListener("click", resetSimulation);

document.getElementById("report-btn").addEventListener(
    "click",
    downloadReport
);

// Redraw chart when browser size changes
window.addEventListener("resize", drawHistoryChart);

// Initialize dashboard
async function initializeDashboard() {
    createGrid();

    try {
        const data = await apiRequest("/api/grid");
        renderGrid(data.fire_grid);

        const stats = await apiRequest("/api/statistics");
        updateStatistics(stats);

        await Promise.all([
            loadEnvironment(),
            loadRiskMap(),
            refreshAdvancedDashboard()
        ]);

        activityElement.textContent =
            "Dashboard connected to Flask backend.";

    } catch (error) {
        activityElement.textContent =
            "Backend connection failed: " + error.message;
    }
}

initializeDashboard();
