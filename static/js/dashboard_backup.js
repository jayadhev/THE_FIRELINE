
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
let riskLevels = {};
let windSpeedUnit = "m/s";

// --------------------------------------------------
// CREATE 4096 GRID CELLS
// --------------------------------------------------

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

// --------------------------------------------------
// RENDER FIRE AND RISK GRID
// --------------------------------------------------

function renderGrid(fireGrid) {
    if (!fireGrid || !gridElement.children.length) return;

    const cells = gridElement.children;

    for (let row = 0; row < 64; row++) {
        for (let col = 0; col < 64; col++) {
            const index = row * 64 + col;
            const risk = riskLevels[`${row}-${col}`] || "MODERATE";

            cells[index].className =
                "cell risk-" + risk.toLowerCase();

            if (fireGrid[row][col] === 1) {
                cells[index].classList.add("burning");
            }
        }
    }
}

// --------------------------------------------------
// UPDATE SIMULATION STATISTICS
// --------------------------------------------------

function updateStatistics(stats) {
    if (!stats) return;

    burningElement.textContent =
        stats.burning_cells ?? 0;

    burnedElement.textContent =
        Number(stats.burned_percentage ?? 0).toFixed(2) + "%";

    stepElement.textContent =
        stats.time_step ?? stats.time_step_minutes ?? 0;

    statusElement.textContent =
        (stats.time_step ?? 0) > 0 ? "SIMULATING" : "READY";
}

// --------------------------------------------------
// API REQUEST HELPER
// --------------------------------------------------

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

            if (errorData.error) {
                message = errorData.error;
            }
        } catch (_) {}

        throw new Error(message);
    }

    return await response.json();
}

// --------------------------------------------------
// ENVIRONMENTAL MONITORING
// --------------------------------------------------

async function loadEnvironment() {
    try {
        const data = await apiRequest("/api/environment");
        const averages = data.averages || {};

        windSpeedUnit = data.wind_speed_unit || "m/s";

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

        if (data.default_ignition) {
            document.getElementById("ignition-row").value =
                data.default_ignition.row;

            document.getElementById("ignition-col").value =
                data.default_ignition.col;
        }

        const sourceElement = document.getElementById("data-source");

        if (sourceElement) {
            sourceElement.textContent = data.data_source;
        }

        console.log("Official environment loaded:", data.data_source);

    } catch (error) {
        console.error("Environment loading failed:", error);
    }
}

// --------------------------------------------------
// RISK CLASSIFICATION
// --------------------------------------------------

async function loadRiskMap() {
    try {
        const data = await apiRequest("/api/risk-map");

        const cells = Array.isArray(data)
            ? data
            : (data.cells || []);

        const counts = {
            LOW: 0,
            MODERATE: 0,
            HIGH: 0,
            EXTREME: 0
        };

        riskLevels = {};

        cells.forEach(cell => {
            const level = cell.level;

            if (Object.prototype.hasOwnProperty.call(counts, level)) {
                counts[level]++;
                riskLevels[`${cell.row}-${cell.col}`] = level;
            }
        });

        document.getElementById("risk-low").textContent = counts.LOW;
        document.getElementById("risk-moderate").textContent = counts.MODERATE;
        document.getElementById("risk-high").textContent = counts.HIGH;
        document.getElementById("risk-extreme").textContent = counts.EXTREME;

        console.log("Risk classification loaded:", counts);

    } catch (error) {
        console.error("Risk map loading failed:", error);
    }
}

// --------------------------------------------------
// GRID CELL INSPECTION
// --------------------------------------------------

async function inspectCell(row, col) {
    try {
        const cell = await apiRequest(`/api/cell/${row}/${col}`);

        const details = document.getElementById("cell-details");

        const display = value =>
            value === null || value === undefined || value === ""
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
                <strong>Fuel Availability Proxy</strong>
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

// --------------------------------------------------
// FIRE SPREAD ANALYTICS CHART
// --------------------------------------------------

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

// --------------------------------------------------
// LOAD SIMULATION HISTORY
// --------------------------------------------------

async function loadHistory() {
    try {
        const data = await apiRequest("/api/history");

        historyData = Array.isArray(data)
            ? data
            : (data.history || []);

        drawHistoryChart();

    } catch (error) {
        console.error("History loading failed:", error);
    }
}

// --------------------------------------------------
// SIMULATION COMPARISON
// --------------------------------------------------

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

// --------------------------------------------------
// REFRESH ADVANCED DASHBOARD
// --------------------------------------------------

async function refreshAdvancedDashboard() {
    await Promise.all([
        loadHistory(),
        loadComparison()
    ]);
}

// --------------------------------------------------
// START SIMULATION
// --------------------------------------------------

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

        running = true;

        renderGrid(data.fire_grid);
        updateStatistics(data.statistics);

        statusElement.textContent = "RUNNING";

        activityElement.textContent =
            `Fire initiated at Row ${row}, Column ${col}.`;

        await refreshAdvancedDashboard();

    } catch (error) {
        activityElement.textContent = error.message;
    }
}

// --------------------------------------------------
// EXECUTE ONE SIMULATION STEP
// --------------------------------------------------

async function nextStep() {
    if (!running) {
        activityElement.textContent =
            "Start the simulation first.";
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

// --------------------------------------------------
// AUTOMATIC SIMULATION
// --------------------------------------------------

function startAutoRun() {
    if (!running || autoInterval !== null) return;

    autoButton.textContent = "⏸ PAUSE AUTO RUN";

    autoInterval = setInterval(async () => {
        if (autoInterval === null) return;
        await nextStep();
    }, 1200);
}

// --------------------------------------------------
// PAUSE AUTOMATIC SIMULATION
// --------------------------------------------------

function stopAutoRun() {
    if (autoInterval !== null) {
        clearInterval(autoInterval);
        autoInterval = null;
    }

    autoButton.textContent = "▶ RESUME AUTO RUN";
}

// --------------------------------------------------
// RESET SIMULATION
// --------------------------------------------------

async function resetSimulation() {
    stopAutoRun();

    try {
        const data = await apiRequest("/api/reset", "POST");

        running = false;
        historyData = [];

        renderGrid(data.fire_grid);
        updateStatistics(data.statistics);

        statusElement.textContent = "READY";

        activityElement.textContent =
            "Simulation reset successfully.";

        await refreshAdvancedDashboard();

    } catch (error) {
        activityElement.textContent = error.message;
    }
}

// --------------------------------------------------
// DOWNLOAD CSV REPORT
// --------------------------------------------------

function downloadReport() {
    window.location.href = "/api/report";
}

// --------------------------------------------------
// BUTTON EVENTS
// --------------------------------------------------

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

window.addEventListener("resize", drawHistoryChart);

// --------------------------------------------------
// INITIALIZE DASHBOARD
// --------------------------------------------------

async function initializeDashboard() {
    createGrid();

    autoButton.textContent = "▶ RESUME AUTO RUN";

    try {
        const data = await apiRequest("/api/grid");
        const stats = await apiRequest("/api/statistics");

        await Promise.all([
            loadEnvironment(),
            loadRiskMap()
        ]);

        renderGrid(data.fire_grid);
        updateStatistics(stats);

        await refreshAdvancedDashboard();

        activityElement.textContent =
            "Dashboard connected to official data backend.";

        console.log("THE FIRELINE dashboard initialized.");

    } catch (error) {
        activityElement.textContent =
            "Backend connection failed: " + error.message;

        console.error("Dashboard initialization failed:", error);
    }
}

initializeDashboard();
