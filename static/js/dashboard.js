
// ==================================================
// THE FIRELINE - MAIN DASHBOARD JAVASCRIPT
// Official Dataset + Kishore AI + Sudheer Integration
// ==================================================

// --------------------------------------------------
// GRID ELEMENTS
// --------------------------------------------------

const gridElements = [
    document.getElementById("fire-grid"),
    document.getElementById("fire-grid-simulation"),
    document.getElementById("fire-grid-monitoring")
].filter(Boolean);

const gridElement = document.getElementById("fire-grid");

// --------------------------------------------------
// DASHBOARD ELEMENTS
// --------------------------------------------------

const burningElement = document.getElementById("burning");
const burnedElement = document.getElementById("burned");
const stepElement = document.getElementById("step");
const statusElement = document.getElementById("simulation-status");
const activityElement = document.getElementById("activity");

const startButton = document.getElementById("start-btn");
const stepButton = document.getElementById("step-btn");
const autoButton = document.getElementById("auto-btn");
const resetButton = document.getElementById("reset-btn");
const reportButton = document.getElementById("report-btn");

let autoInterval = null;
let running = false;
let stepInProgress = false;

let historyData = [];
let riskLevels = {};
let windSpeedUnit = "m/s";

// --------------------------------------------------
// SAFE ELEMENT UPDATE
// --------------------------------------------------

function setText(id, value) {

    const element = document.getElementById(id);

    if (element) {
        element.textContent = value;
    }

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
// CREATE ALL GRID CELLS
// --------------------------------------------------

function createGrid() {

    gridElements.forEach(grid => {

        grid.innerHTML = "";

        for (let i = 0; i < 4096; i++) {

            const cell = document.createElement("div");

            cell.className = "cell";

            const row = Math.floor(i / 64);
            const col = i % 64;

            cell.dataset.row = row;
            cell.dataset.col = col;

            grid.appendChild(cell);

        }

        // Event delegation for reliable cell inspection
        grid.addEventListener("click", event => {

            const cell = event.target.closest(".cell");

            if (!cell || !grid.contains(cell)) {
                return;
            }

            const row = Number(cell.dataset.row);
            const col = Number(cell.dataset.col);

            if (
                Number.isInteger(row) &&
                Number.isInteger(col) &&
                row >= 0 && row < 64 &&
                col >= 0 && col < 64
            ) {

                inspectCell(row, col);

            }

        });

    });

}

// --------------------------------------------------
// RENDER FIRE AND RISK IN ALL GRIDS
// --------------------------------------------------

function renderGrid(fireGrid) {

    if (!fireGrid || !Array.isArray(fireGrid)) {
        return;
    }

    gridElements.forEach(grid => {

        if (grid.children.length !== 4096) {
            return;
        }

        const cells = grid.children;

        for (let row = 0; row < 64; row++) {

            for (let col = 0; col < 64; col++) {

                const index = row * 64 + col;

                const risk =
                    riskLevels[`${row}-${col}`] || "MODERATE";

                cells[index].className =
                    "cell risk-" + risk.toLowerCase();

                if (
                    fireGrid[row] &&
                    fireGrid[row][col] === 1
                ) {

                    cells[index].classList.add("burning");

                }

                if (
                    fireGrid[row] &&
                    fireGrid[row][col] === 2
                ) {

                    cells[index].classList.add("burned");

                }

            }

        }

    });

}

// --------------------------------------------------
// UPDATE SIMULATION STATISTICS
// --------------------------------------------------

function updateStatistics(stats) {

    if (!stats) return;

    setText("burning", stats.burning_cells ?? 0);

    setText(
        "burned",
        Number(stats.burned_percentage ?? 0).toFixed(2) + "%"
    );

    setText(
        "step",
        stats.time_step ?? 0
    );

    setText(
        "simulation-status",
        (stats.time_step ?? 0) > 0 ? "SIMULATING" : "READY"
    );

}

// --------------------------------------------------
// ENVIRONMENTAL MONITORING
// --------------------------------------------------

async function loadEnvironment() {

    try {

        const data = await apiRequest("/api/environment");

        const averages = data.averages || {};

        windSpeedUnit = data.wind_speed_unit || "m/s";

        const format = value =>
            Number.isFinite(Number(value))
                ? Number(value).toFixed(2)
                : "Not available";

        setText(
            "env-temperature",
            format(averages.temperature) + " °C"
        );

        setText(
            "env-humidity",
            format(averages.humidity) + " %"
        );

        setText(
            "env-wind",
            format(averages.wind_speed) + " " + windSpeedUnit
        );

        setText(
            "env-vegetation",
            format(averages.vegetation_density) + " %"
        );

        setText(
            "env-moisture",
            format(averages.fuel_moisture) + " %"
        );

        setText(
            "env-slope",
            format(averages.slope) + "°"
        );

        if (data.default_ignition) {

            const rowInput =
                document.getElementById("ignition-row");

            const colInput =
                document.getElementById("ignition-col");

            if (rowInput) {
                rowInput.value = data.default_ignition.row;
            }

            if (colInput) {
                colInput.value = data.default_ignition.col;
            }

        }

        setText("data-source", data.data_source ?? "Unknown");

        console.log("Environment loaded:", data.data_source);

    } catch (error) {

        console.error("Environment loading failed:", error);

    }

}

// --------------------------------------------------
// LOAD AI RISK MAP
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

            const level = String(cell.level || "MODERATE").toUpperCase();

            if (Object.prototype.hasOwnProperty.call(counts, level)) {

                counts[level]++;

                riskLevels[
                    `${cell.row}-${cell.col}`
                ] = level;

            }

        });

        setText("risk-low", counts.LOW);
        setText("risk-moderate", counts.MODERATE);
        setText("risk-high", counts.HIGH);
        setText("risk-extreme", counts.EXTREME);

        console.log("Risk classification loaded:", counts);

    } catch (error) {

        console.error("Risk map loading failed:", error);

    }

}

// --------------------------------------------------
// GRID CELL INSPECTION
// --------------------------------------------------

async function inspectCell(row, col) {

    const details = document.getElementById("cell-details");

    if (!details) {
        console.error("Cell inspection panel not found.");
        return;
    }

    details.textContent = "Loading cell information...";

    try {

        const cell = await apiRequest(
            `/api/cell/${row}/${col}`
        );

        if (!cell || cell.success === false) {
            throw new Error(cell?.error || "Invalid cell response.");
        }

        const display = value => {

            if (
                value === null ||
                value === undefined ||
                value === ""
            ) {
                return "Not available";
            }

            return Number.isFinite(Number(value))
                ? Number(value).toFixed(2)
                : String(value);

        };

        const fields = [
            ["Cell ID", cell.cell_id ?? "Not available"],
            ["Grid Position", `Row ${cell.row}, Column ${cell.col}`],
            ["Temperature", `${display(cell.temperature)} °C`],
            ["Humidity", `${display(cell.humidity)} %`],
            ["Wind Speed", `${display(cell.wind_speed)} ${windSpeedUnit}`],
            ["Fuel Availability Proxy", `${display(cell.vegetation_density)} %`],
            ["Fuel Moisture", `${display(cell.fuel_moisture)} %`],
            ["Slope", `${display(cell.slope)}°`],
            ["Risk Score", `${display(cell.risk_score)}/100`],
            ["Risk Level", cell.risk_level ?? "Not available"],
            ["Fire Status", cell.burning ? "BURNING" : "NOT BURNING"]
        ];

        details.replaceChildren();

        fields.forEach(([label, value]) => {

            const rowElement = document.createElement("div");
            rowElement.className = "cell-info-row";

            const strong = document.createElement("strong");
            strong.textContent = label;

            const span = document.createElement("span");
            span.textContent = value;

            rowElement.appendChild(strong);
            rowElement.appendChild(span);

            details.appendChild(rowElement);

        });

        console.log("Cell inspection successful:", cell.cell_id);

    } catch (error) {

        details.textContent =
            "Unable to inspect this cell: " + error.message;

        console.error("Cell inspection failed:", error);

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
            (
                values.length === 1
                    ? 0
                    : index / (values.length - 1) * chartWidth
            );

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
            (
                values.length === 1
                    ? 0
                    : index / (values.length - 1) * chartWidth
            );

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

        setText("compare-initial", data.initial_burning_cells ?? 0);
        setText("compare-current", data.current_burning_cells ?? 0);
        setText("compare-additional", data.additional_burning_cells ?? 0);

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

    const rowInput = document.getElementById("ignition-row");
    const colInput = document.getElementById("ignition-col");

    if (!rowInput || !colInput) {
        console.error("Ignition coordinate inputs not found.");
        return;
    }

    const row = Number(rowInput.value);
    const col = Number(colInput.value);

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

        setText("simulation-status", "RUNNING");

        setText(
            "activity",
            `Fire initiated at Row ${row}, Column ${col}.`
        );

        await refreshAdvancedDashboard();

    } catch (error) {

        setText("activity", error.message);

        console.error("Simulation start failed:", error);

    }

}

// --------------------------------------------------
// EXECUTE ONE SIMULATION STEP
// --------------------------------------------------

async function nextStep() {

    if (!running) {

        setText("activity", "Start the simulation first.");

        return;

    }

    if (stepInProgress) return;

    stepInProgress = true;

    try {

        const data = await apiRequest(
            "/api/step",
            "POST"
        );

        renderGrid(data.fire_grid);
        updateStatistics(data.statistics);

        setText(
            "activity",
            `Simulation step ${data.statistics.time_step} completed. ` +
            `${data.statistics.burning_cells} burning cells detected.`
        );

        await refreshAdvancedDashboard();

    } catch (error) {

        stopAutoRun();

        setText("activity", error.message);

        console.error("Simulation step failed:", error);

    } finally {

        stepInProgress = false;

    }

}

// --------------------------------------------------
// AUTOMATIC SIMULATION
// --------------------------------------------------

function startAutoRun() {

    if (!running || autoInterval !== null) {
        return;
    }

    if (autoButton) {
        autoButton.textContent = "⏸ PAUSE AUTO RUN";
    }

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

    if (autoButton) {
        autoButton.textContent = "▶ RESUME AUTO RUN";
    }

}

// --------------------------------------------------
// RESET SIMULATION
// --------------------------------------------------

async function resetSimulation() {

    stopAutoRun();

    try {

        const data = await apiRequest(
            "/api/reset",
            "POST"
        );

        running = false;
        historyData = [];

        renderGrid(data.fire_grid);
        updateStatistics(data.statistics);

        setText("simulation-status", "READY");
        setText("activity", "Simulation reset successfully.");

        await refreshAdvancedDashboard();

    } catch (error) {

        setText("activity", error.message);

        console.error("Simulation reset failed:", error);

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

if (startButton) {
    startButton.addEventListener("click", startSimulation);
}

if (stepButton) {
    stepButton.addEventListener("click", nextStep);
}

if (autoButton) {

    autoButton.addEventListener("click", () => {

        if (autoInterval !== null) {
            stopAutoRun();
        } else {
            startAutoRun();
        }

    });

}

if (resetButton) {
    resetButton.addEventListener("click", resetSimulation);
}

if (reportButton) {
    reportButton.addEventListener("click", downloadReport);
}

window.addEventListener("resize", drawHistoryChart);

// --------------------------------------------------
// INITIALIZE DASHBOARD
// --------------------------------------------------

async function initializeDashboard() {

    createGrid();

    if (autoButton) {
        autoButton.textContent = "▶ RESUME AUTO RUN";
    }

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

        if (activityElement) {

            activityElement.textContent =
                "Dashboard connected to official data backend.";

        }

        console.log(
            "THE FIRELINE dashboard initialized successfully."
        );

    } catch (error) {

        if (activityElement) {

            activityElement.textContent =
                "Backend connection failed: " + error.message;

        }

        console.error("Dashboard initialization failed:", error);

    }

}

initializeDashboard();
