// --- Global State ---
let API = null;
function getAPI() {
    if (!API) API = window.pywebview?.api;
    return API;
}

window.scriptLoaded = true;
window.step1 = true;
let currentView = 'hardware';
window.step2 = true;
let telemetryInterval = null;
window.step3 = true;
let benchmarkWS = null;
window.step4 = true;

// --- Navigation ---
document.querySelectorAll('.nav-btn').forEach(btn => {
    btn.addEventListener('click', () => switchView(btn.dataset.view));
});

function switchView(viewName) {
    document.querySelectorAll('.view').forEach(v => v.classList.remove('active'));
    document.querySelectorAll('.nav-btn').forEach(b => b.classList.remove('active'));
    document.getElementById('view-' + viewName).classList.add('active');
    document.querySelector('[data-view="' + viewName + '"]').classList.add('active');
    currentView = viewName;
    loadViewData(viewName);
}

// --- Telemetry Polling ---
async function startTelemetry() {
    telemetryInterval = setInterval(updateTelemetry, 2000);
    await updateTelemetry();
}

async function updateTelemetry() {
    try {
        const info = await getAPI().get_system_info();
        if (info.error) return;

        document.getElementById('cpuValue').textContent = info.cpu_percent.toFixed(1) + '%';
        document.getElementById('cpuValue').className = 'telemetry-value ' + (info.cpu_percent > 80 ? 'warn' : 'ok');
        document.getElementById('ramValue').textContent = info.memory_percent.toFixed(1) + '%';
        document.getElementById('ramValue').className = 'telemetry-value ' + (info.memory_percent > 85 ? 'warn' : 'ok');

        // GPU cards
        const container = document.getElementById('gpuContainer');
        if (info.gpus && info.gpus.length) {
            container.innerHTML = info.gpus.map(gpu => `
                <div class="gpu-card">
                    <div class="gpu-header"><span class="gpu-name">GPU ${gpu.index}: ${gpu.name}</span><span>${gpu.temperature_c.toFixed(0)}°C</span></div>
                    <div class="gpu-bars">
                        <div class="gpu-bar-row">
                            <span class="gpu-bar-label">VRAM</span>
                            <div class="gpu-bar-track"><div class="gpu-bar-fill vram" style="width: ${(gpu.memory_used_mb/gpu.memory_total_mb)*100}%"></div></div>
                            <span class="gpu-bar-value">${(gpu.memory_used_mb/1024).toFixed(1)}/${(gpu.memory_total_mb/1024).toFixed(1)} GB</span>
                        </div>
                        <div class="gpu-bar-row">
                            <span class="gpu-bar-label">Util</span>
                            <div class="gpu-bar-track"><div class="gpu-bar-fill util" style="width: ${gpu.utilization_pct}%"></div></div>
                            <span class="gpu-bar-value">${gpu.utilization_pct.toFixed(0)}%</span>
                        </div>
                        <div class="gpu-bar-row">
                            <span class="gpu-bar-label">Power</span>
                            <div class="gpu-bar-track"><div class="gpu-bar-fill power" style="width: ${(gpu.power_watts/350)*100}%"></div></div>
                            <span class="gpu-bar-value">${gpu.power_watts.toFixed(0)}W</span>
                        </div>
                    </div>
                </div>
            `).join('');
        } else {
            container.innerHTML = '<span class="telemetry-label">No GPUs</span>';
        }

        // System info
        document.getElementById('sysPlatform').textContent = info.platform;
        document.getElementById('sysCpuCores').textContent = info.cpu_count;
        document.getElementById('sysCpuUsage').textContent = info.cpu_percent.toFixed(1) + '%';
        document.getElementById('sysRam').textContent = `${info.memory_available_gb.toFixed(1)} / ${info.memory_total_gb.toFixed(1)} GB`;
        document.getElementById('sysDisk').textContent = Object.values(info.disk_usage).join(' GB, ') + ' GB';

        // Services
        const models = await getAPI().list_models();
        const servicesTbody = document.getElementById('servicesTable');
        const loadedModels = models.data || [];
        const uniqueModels = [...new Set(loadedModels.map(m => m.id))];
        servicesTbody.innerHTML = `
            <tr><td>LM Studio / llama.cpp</td><td><span class="badge ok">Online</span></td><td>${getAPI().backend_url}</td><td>${uniqueModels.length} loaded</td></tr>
        `;
    } catch (e) {
        console.error('Telemetry error:', e);
    }
}

// --- View Data Loading ---
async function loadViewData(view) {
    switch (view) {
        case 'hardware':
            await loadGPUTable();
            break;
        case 'models':
            await loadModelsTable();
            break;
        case 'compatibility':
            await loadModelOptions();
            break;
        case 'benchmark':
            await loadBenchModels();
            break;
        case 'optimization':
            await loadOptModels();
            break;
        case 'leaderboard':
            await loadHistory();
            break;
    }
}

async function loadGPUTable() {
    const info = await getAPI().get_system_info();
    const container = document.getElementById('gpuTableContainer');
    if (info.gpus && info.gpus.length) {
        container.innerHTML = `
            <table>
                <thead><tr><th>GPU</th><th>VRAM</th><th>Temp</th><th>Power</th><th>Util</th></tr></thead>
                <tbody>${info.gpus.map(g => `
                    <tr>
                        <td>${g.name} (GPU ${g.index})</td>
                        <td>${(g.memory_used_mb/1024).toFixed(1)} / ${(g.memory_total_mb/1024).toFixed(1)} GB</td>
                        <td>${g.temperature_c.toFixed(0)}°C</td>
                        <td>${g.power_watts.toFixed(0)} W</td>
                        <td>${g.utilization_pct.toFixed(0)}%</td>
                    </tr>
                `).join('')}</tbody>
            </table>
        `;
    }
}

async function loadModelsTable() {
    const models = await getAPI().list_models();
    const tbody = document.getElementById('modelsTableBody');
    const loaded = models.data || [];
    if (loaded.length === 0) {
        tbody.innerHTML = '<tr><td colspan="6" style="text-align:center;color:var(--text-muted);padding:32px;">No models loaded. Use LM Studio to load models.</td></tr>';
        return;
    }
    tbody.innerHTML = loaded.map(m => `
        <tr>
            <td>${m.id}</td>
            <td>LM Studio</td>
            <td>--</td>
            <td>--</td>
            <td><span class="badge ok">Loaded</span></td>
            <td><button class="btn danger" style="padding:4px 8px;font-size:11px;" onclick="deleteModel('${m.id}')">Delete</button></td>
        </tr>
    `).join('');
}

async function deleteModel(name) {
    if (!confirm(`Delete model ${name}?`)) return;
    const result = await getAPI().delete_model(name);
    if (result.success) {
        loadModelsTable();
        getAPI().notify('Model Deleted', `${name} removed successfully`);
    } else {
        getAPI().notify('Error', result.error, 'critical');
    }
}

function pickModelFolder() {
    getAPI().pick_folder('Select Model Storage Directory').then(path => {
        if (path) getAPI().notify('Model Directory', `Set to: ${path}`);
    });
}

function refreshModels() {
    loadModelsTable();
    getAPI().notify('Refreshing', 'Model list updated');
}

// --- Compatibility ---
async function loadModelOptions() {
    const models = await getAPI().list_models();
    const loaded = models.data || [];
    const unique = [...new Set(loaded.map(m => m.id))];
    const select = document.getElementById('optModel');
    select.innerHTML = unique.map(m => `<option value="${m}">${m}</option>`).join('');
}

async function computeRecommendations() {
    const priority = document.getElementById('prioritySelect').value;
    const vramLimit = document.getElementById('vramLimit').value;
    const container = document.getElementById('recommendationsContainer');
    container.innerHTML = '<div class="empty-state"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/></svg><p>Computing recommendations...</p></div>';

    // Mock computation - in real app this would call backend
    await new Promise(r => setTimeout(r, 1000));
    const models = await getAPI().list_models();
    const loaded = models.data || [];
    const unique = [...new Set(loaded.map(m => m.id))];

    container.innerHTML = unique.map(m => `
        <div class="panel" style="margin-bottom: 12px;">
            <div class="panel-body" style="display: flex; justify-content: space-between; align-items: center; padding: 16px;">
                <div>
                    <strong>${m}</strong>
                    <div style="font-size: 12px; color: var(--text-muted); margin-top: 4px;">Priority: ${priority} | VRAM Limit: ${vramLimit}GB</div>
                </div>
                <span class="badge ok">Full GPU Fit</span>
            </div>
        </div>
    `).join('');
}

// --- Benchmark ---
async function loadBenchModels() {
    const models = await getAPI().list_models();
    const loaded = models.data || [];
    const unique = [...new Set(loaded.map(m => m.id))];
    const container = document.getElementById('benchModelList');
    container.innerHTML = unique.map(m => `
        <label style="display: flex; align-items: center; gap: 8px; padding: 8px 12px; background: var(--bg-deep); border: 1px solid var(--border); border-radius: var(--radius); cursor: pointer;">
            <input type="checkbox" value="${m}" checked style="accent-color: var(--accent-lavender);">
            <span>${m}</span>
        </label>
    `).join('');
}

function startBenchmark() {
    const models = Array.from(document.querySelectorAll('#benchModelList input:checked')).map(c => c.value);
    if (models.length === 0) return;
    document.getElementById('benchEmptyState').style.display = 'none';
    document.getElementById('benchResultsTable').style.display = 'table';
    // Simulate benchmark
    simulateBenchmark(models);
}

function simulateBenchmark(models) {
    let prompt = 0;
    const total = models.length * 10;
    const interval = setInterval(() => {
        prompt++;
        document.getElementById('benchCurrentPrompt').textContent = `${prompt} / ${total}`;
        document.getElementById('benchProgressOverall').style.width = (prompt/total*100) + '%';
        document.getElementById('benchTtft').textContent = (Math.random()*200+50).toFixed(0) + ' ms';
        document.getElementById('benchTps').textContent = (Math.random()*50+20).toFixed(1);
        document.getElementById('benchVram').textContent = (Math.random()*4+2).toFixed(1) + ' GB';
        document.getElementById('benchPower').textContent = (Math.random()*50+20).toFixed(0) + ' W';

        if (prompt >= total) {
            clearInterval(interval);
            getAPI().notify('Benchmark Complete', `${models.length} models finished`);
            // Add to results table
            models.forEach(m => {
                const row = document.createElement('tr');
                row.innerHTML = `
                    <td>${m}</td><td>Standard</td><td>${(Math.random()*200+50).toFixed(0)}</td>
                    <td>${(Math.random()*50+20).toFixed(1)}</td><td>${(Math.random()*4+2).toFixed(1)} GB</td>
                    <td><span class="badge ok">Done</span></td>
                    <td><button class="btn" style="padding:2px 8px;font-size:11px;">Export</button></td>
                `;
                document.getElementById('benchResultsBody').appendChild(row);
            });
        }
    }, 500);
}

function pauseBenchmark() { alert('Pause not implemented in demo'); }
function cancelBenchmark() { alert('Cancel not implemented in demo'); }

// --- Optimization ---
async function loadOptModels() {
    await loadModelOptions();
}

function runOptimizationTest() {
    const model = document.getElementById('optModel').value;
    const ngl = document.getElementById('optNgl').value;
    const ctx = document.getElementById('optCtx').value;
    document.getElementById('optEmptyState').style.display = 'none';
    document.getElementById('optResultsTable').style.display = 'table';
    const tbody = document.getElementById('optResultsBody');
    tbody.innerHTML = '';
    for (let i = 0; i < 5; i++) {
        const row = document.createElement('tr');
        row.innerHTML = `
            <td>ngl=${ngl}, ctx=${ctx}, threads=8</td>
            <td>${(Math.random()*200+50).toFixed(0)} ms</td>
            <td>${(Math.random()*50+20).toFixed(1)}</td>
            <td>${(Math.random()*4+2).toFixed(1)} GB</td>
            <td>${(Math.random()*100).toFixed(0)}</td>
        `;
        tbody.appendChild(row);
    }
}

// --- Leaderboard/History ---
async function loadHistory() {
    // Mock history
    const tbody = document.getElementById('historyBody');
    tbody.innerHTML = `
        <tr><td colspan="7" style="text-align:center;color:var(--text-muted);padding:32px;">Run benchmarks to populate history</td></tr>
    `;
}

// --- Modal ---
function openModal(title, body, footer) {
    document.getElementById('modalTitle').textContent = title;
    document.getElementById('modalBody').innerHTML = body;
    document.getElementById('modalFooter').innerHTML = footer;
    document.getElementById('modalOverlay').classList.add('active');
}
function closeModal() {
    document.getElementById('modalOverlay').classList.remove('active');
}
document.getElementById('modalOverlay').addEventListener('click', e => {
    if (e.target === e.currentTarget) closeModal();
});

// --- Init ---
async function init() {
    try {
        window.initRan = true;
        await startTelemetry();
        loadViewData('hardware');
    } catch (e) {
        window.initError = e.message;
        console.error('Init error:', e);
    }
}
window.readyStateAtInit = document.readyState;
if (document.readyState === 'loading') {
    window.elseBranchRan = false;
    document.addEventListener('DOMContentLoaded', init);
} else {
    window.elseBranchRan = true;
    init();
}