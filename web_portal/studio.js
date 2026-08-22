/**
 * Coda Matrix — Cinematic Studio JavaScript
 * Handles script analysis, asset provision, and movie generation.
 */

const API_BASE = window.location.origin;

// ─── State ───
let currentAssets = [];
let isAnalyzing = false;

// ─── Init ───
document.addEventListener('DOMContentLoaded', () => {
    const textarea = document.getElementById('script-input');
    textarea.addEventListener('input', updateCharCount);
    updateCharCount();
});

// ─── Character Count ───
function updateCharCount() {
    const textarea = document.getElementById('script-input');
    const text = textarea.value;
    const lines = text.split('\n').length;
    document.getElementById('char-count').textContent =
        `${text.length} caracteres | ${lines} lineas`;
}

// ─── Toast Notifications ───
function showToast(message, type = 'info', duration = 4000) {
    const container = document.getElementById('toast-container');
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    toast.textContent = message;
    container.appendChild(toast);
    setTimeout(() => {
        toast.style.opacity = '0';
        toast.style.transform = 'translateY(-10px)';
        toast.style.transition = 'all 0.3s';
        setTimeout(() => toast.remove(), 300);
    }, duration);
}

// ─── Analyze Script ───
async function analyzeScript() {
    const script = document.getElementById('script-input').value.trim();
    if (!script) {
        showToast('Pegue un guion antes de analizar.', 'error');
        return;
    }

    const btn = document.getElementById('btn-analyze');
    btn.disabled = true;
    btn.innerHTML = '<span class="spinner"></span> Analizando...';
    isAnalyzing = true;

    try {
        const response = await fetch(`${API_BASE}/api/studio/analyze`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ script })
        });

        if (!response.ok) {
            throw new Error(`HTTP ${response.status}`);
        }

        const data = await response.json();
        currentAssets = data.assets || [];

        renderAssets(currentAssets);
        updateBadges(data);
        updateGenerateButton();

        showToast(
            `Guion analizado: ${data.total} activos detectados ` +
            `(${data.characters} personajes, ${data.environments} ambientes, ` +
            `${data.vehicles} vehiculos, ${data.effects} efectos)`,
            'success'
        );

    } catch (err) {
        showToast(`Error al analizar: ${err.message}`, 'error');
    } finally {
        btn.disabled = false;
        btn.innerHTML = 'Analizar Guion';
        isAnalyzing = false;
    }
}

// ─── Render Asset Cards ───
function renderAssets(assets) {
    const list = document.getElementById('asset-list');
    const emptyState = document.getElementById('empty-state');

    if (assets.length === 0) {
        list.innerHTML = '';
        list.appendChild(emptyState || createEmptyState());
        document.getElementById('asset-summary').textContent = 'Sin analizar';
        return;
    }

    const pending = assets.filter(a => a.status === 'Pending').length;
    const provided = assets.filter(a => a.status === 'Provided').length;
    document.getElementById('asset-summary').textContent =
        `${provided}/${assets.length} proporcionados | ${pending} pendientes`;

    list.innerHTML = assets.map(asset => createAssetCard(asset)).join('');
}

function createEmptyState() {
    const div = document.createElement('div');
    div.className = 'empty-state';
    div.id = 'empty-state';
    div.innerHTML = `
        <span class="icon">🎬</span>
        <p>Pegue un guion y presione<br>"Analizar Guion" para detectar activos</p>
    `;
    return div;
}

function createAssetCard(asset) {
    const typeClass = asset.asset_type.toLowerCase();
    const statusClass = asset.status.toLowerCase();
    const isProvided = asset.status === 'Provided';

    const typeLabels = {
        'Character': 'Personaje',
        'Environment': 'Ambiente',
        'Vehicle': 'Vehiculo',
        'Effect': 'Efecto VFX'
    };
    const typeLabel = typeLabels[asset.asset_type] || asset.asset_type;

    const promptTexts = {
        'Character': 'Pegue el modelo 3D o URL de imagen del personaje aqui',
        'Environment': 'Pegue la imagen de fondo o URL del escenario aqui',
        'Vehicle': 'Pegue el modelo 3D o URL del vehiculo aqui',
        'Effect': 'Pegue el asset VFX o URL del efecto aqui'
    };
    const placeholder = promptTexts[asset.asset_type] || 'Pegue URL del asset aqui';

    return `
        <div class="asset-card ${statusClass}" id="card-${asset.id}">
            <span class="asset-type-badge badge-${typeClass}">${typeLabel}</span>
            <div class="asset-name">${escapeHtml(asset.asset_name)}</div>
            ${asset.source_fragment ?
                `<div class="asset-fragment">"${escapeHtml(truncate(asset.source_fragment, 120))}"</div>` : ''}
            ${isProvided ? `
                <div class="asset-input-row">
                    <span style="font-size:.7rem;color:var(--green);font-family:var(--font-mono)">
                        ✓ ${escapeHtml(truncate(asset.provided_url, 40))}
                    </span>
                </div>
            ` : `
                <div class="asset-input-row">
                    <input type="text" class="asset-url-input"
                           id="input-${asset.id}"
                           placeholder="${placeholder}"
                           onkeydown="if(event.key==='Enter')provideAsset('${asset.id}')">
                    <button class="btn btn-green btn-sm" onclick="provideAsset('${asset.id}')">
                        Proveer
                    </button>
                </div>
            `}
            <div class="asset-status ${statusClass}">
                ${isProvided ? '✓ Proporcionado' : '⏳ Pendiente'}
            </div>
        </div>
    `;
}

// ─── Provide Asset ───
async function provideAsset(assetId) {
    const input = document.getElementById(`input-${assetId}`);
    if (!input) return;

    const url = input.value.trim();
    if (!url) {
        showToast('Pegue una URL o dato antes de proveer el asset.', 'error');
        input.focus();
        return;
    }

    try {
        const response = await fetch(`${API_BASE}/api/studio/provide-asset`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ asset_id: assetId, url })
        });

        const data = await response.json();

        if (!response.ok || !data.success) {
            showToast(data.message || 'Error al proveer asset.', 'error');
            return;
        }

        // Update local state
        const asset = currentAssets.find(a => a.id === assetId);
        if (asset) {
            asset.status = 'Provided';
            asset.provided_url = url;
        }

        renderAssets(currentAssets);
        updateGenerateButton();
        showToast(data.message, 'success');

    } catch (err) {
        showToast(`Error: ${err.message}`, 'error');
    }
}

// ─── Generate Movie ───
async function generateMovie() {
    const script = document.getElementById('script-input').value.trim();
    if (!script) {
        showToast('No hay guion para generar.', 'error');
        return;
    }

    const btn = document.getElementById('btn-generate');
    btn.disabled = true;
    btn.innerHTML = '<span class="spinner"></span> Rodando...';

    try {
        const response = await fetch(`${API_BASE}/api/studio/generate`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ script, assets: currentAssets })
        });

        const data = await response.json();

        if (!response.ok || !data.success) {
            showToast(data.message, 'error', 6000);
            return;
        }

        showToast(data.message, 'success', 8000);

    } catch (err) {
        showToast(`Error: ${err.message}`, 'error');
    } finally {
        updateGenerateButton();
        btn.innerHTML = 'Rodar Pelicula';
    }
}

// ─── Update Generate Button ───
function updateGenerateButton() {
    const btn = document.getElementById('btn-generate');
    const allProvided = currentAssets.length > 0 &&
        currentAssets.every(a => a.status === 'Provided');
    btn.disabled = !allProvided || isAnalyzing;

    if (allProvided) {
        btn.className = 'btn btn-green';
    } else {
        btn.className = 'btn btn-magenta';
    }
}

// ─── Update Badges ───
function updateBadges(data) {
    document.getElementById('badge-chars').textContent = `${data.characters} Personajes`;
    document.getElementById('badge-envs').textContent = `${data.environments} Ambientes`;
    document.getElementById('badge-vehs').textContent = `${data.vehicles} Vehiculos`;
    document.getElementById('badge-fx').textContent = `${data.effects} Efectos`;
}

// ─── Helpers ───
function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

function truncate(text, maxLen) {
    if (text.length <= maxLen) return text;
    return text.substring(0, maxLen - 3) + '...';
}
