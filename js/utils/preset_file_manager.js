// js/utils/preset_file_manager.js

// =========================================================================
// Менеджер папок для пресетов 🌐 LLM Prompt Preset
// =========================================================================

import { api } from "../../../scripts/api.js";
import { showPromptDialog, showConfirmDialog, showFolderDeleteDialog, showContextMenu, showSaveAsDialog } from "./dialogs.js";

const BUTTON_STYLE =
    'height:26px;padding:0 10px;' +
    'background:var(--comfy-input-bg,#333);color:var(--input-text,#e0e0e0);' +
    'border:1px solid var(--border-color,#555);border-radius:4px;cursor:pointer;' +
    'font-size:12px;font-family:sans-serif;line-height:1;white-space:nowrap;outline:none;';

const PANEL_STYLE =
    'flex:1;min-height:0;overflow:auto;border:1px solid var(--border-color,#555);border-radius:4px;' +
    'background:var(--comfy-input-bg,#1a1a1a);padding:4px;box-sizing:border-box;';

function makeButton(label, onClick, danger = false, dangerOutline = false) {
    const btn = document.createElement('button');
    btn.textContent = label;
    btn.style.cssText = BUTTON_STYLE;
    const restore = () => {
        btn.style.background = 'var(--comfy-input-bg,#333)';
        btn.style.color = 'var(--input-text,#e0e0e0)';
        btn.style.borderColor = dangerOutline ? '#e74c3c' : 'var(--border-color,#555)';
    };
    btn.addEventListener('mouseenter', () => {
        if (btn.disabled) return;
        btn.style.background = danger ? '#e74c3c' : '#4a90e2';
        btn.style.color = '#fff';
        btn.style.borderColor = danger ? '#e74c3c' : '#4a90e2';
    });
    btn.addEventListener('mouseleave', () => { if (!btn.disabled) restore(); });
    restore();
    btn.addEventListener('click', (e) => {
        e.stopPropagation();
        if (btn.disabled) return;
        onClick();
    });
    return btn;
}

function setButtonEnabled(button, enabled) {
    button.disabled = !enabled;
    button.style.opacity = enabled ? '1' : '0.4';
    button.style.cursor = enabled ? 'pointer' : 'default';
    if (!enabled) {
        button.style.background = 'var(--comfy-input-bg,#333)';
        button.style.color = 'var(--input-text,#e0e0e0)';
        button.style.borderColor = 'var(--border-color,#555)';
    }
}

async function fetchJson(url, options) {
    const res = await api.fetchApi(url, options);
    let data;
    try { data = await res.json(); } catch { data = {}; }
    if (!res.ok) throw new Error(data.error || `Request failed (${res.status})`);
    return data;
}

function postPreset(path, body) {
    return fetchJson(`/simpleqwenvl/presets/${path}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
    });
}

function leafName(path) {
    const parts = path.split('/');
    return parts[parts.length - 1];
}

function parentFolder(name) {
    const idx = name.lastIndexOf('/');
    return idx < 0 ? '' : name.slice(0, idx);
}

const STORAGE_SPLIT = 'simpleqwenvl.presetManager.splitRatio';
const STORAGE_PREVIEW = 'simpleqwenvl.presetManager.previewHeight';
const STORAGE_FONT = 'simpleqwenvl.presetManager.previewFont';
const STORAGE_PREVIEW_SPLIT = 'simpleqwenvl.presetManager.previewSplit';
const STORAGE_SORT = 'simpleqwenvl.presetManager.sort';
const STORAGE_WINDOW = 'simpleqwenvl.presetManager.window.v2';
const MIN_WINDOW_WIDTH = 640;
const MIN_WINDOW_HEIGHT = 500;
const MIN_UPPER_HEIGHT = 180;

function clamp(value, min, max) {
    return Math.min(max, Math.max(min, value));
}

function loadSetting(key, fallback) {
    try {
        const value = localStorage.getItem(key);
        if (value === null) return fallback;
        const number = Number(value);
        return Number.isFinite(number) ? number : fallback;
    } catch {
        return fallback;
    }
}

function saveSetting(key, value) {
    try { localStorage.setItem(key, String(value)); } catch { /* сохранение недоступно */ }
}

function finite(value, fallback) {
    const number = parseFloat(value);
    return Number.isFinite(number) ? number : fallback;
}

let rememberedWindow = null;

function loadWindow() {
    if (rememberedWindow) return rememberedWindow;
    try {
        const raw = localStorage.getItem(STORAGE_WINDOW);
        if (!raw) return {};
        const data = JSON.parse(raw);
        if (data && typeof data === 'object') {
            rememberedWindow = data;
            return data;
        }
    } catch { /* хранилище недоступно */ }
    return {};
}

function saveWindow(state) {
    rememberedWindow = state;
    try { localStorage.setItem(STORAGE_WINDOW, JSON.stringify(state)); } catch { /* сохранение недоступно */ }
}

function loadSort() {
    try {
        const raw = localStorage.getItem(STORAGE_SORT);
        if (!raw) return { mode: 'name', asc: true };
        const data = JSON.parse(raw);
        return {
            mode: data && data.mode === 'size' ? 'size' : 'name',
            asc: data && typeof data.asc === 'boolean' ? data.asc : true,
        };
    } catch {
        return { mode: 'name', asc: true };
    }
}

function saveSort(mode, asc) {
    try { localStorage.setItem(STORAGE_SORT, JSON.stringify({ mode, asc })); } catch { /* сохранение недоступно */ }
}

export function openPromptPresetFileManager({ currentPath = 'None', onPresetsChanged, onSelect } = {}) {
    const overlay = document.createElement('div');
    overlay.style.cssText =
        'position:fixed;top:0;left:0;width:100%;height:100%;' +
        'background:rgba(0,0,0,0.55);z-index:10000;' +
        'display:flex;align-items:center;justify-content:center;';

    const savedWindow = loadWindow();
    const savedSort = loadSort();
    const windowWidth = clamp(
        finite(savedWindow.width, 780),
        MIN_WINDOW_WIDTH,
        Math.max(MIN_WINDOW_WIDTH, window.innerWidth - 8)
    );
    const windowHeight = clamp(
        finite(savedWindow.height, 560),
        MIN_WINDOW_HEIGHT,
        Math.max(MIN_WINDOW_HEIGHT, window.innerHeight - 8)
    );
    const windowLeft = clamp(
        savedWindow.left === undefined
            ? Math.round((window.innerWidth - windowWidth) / 2)
            : finite(savedWindow.left, 0),
        0,
        Math.max(0, window.innerWidth - windowWidth)
    );
    const windowTop = clamp(
        savedWindow.top === undefined
            ? Math.round((window.innerHeight - windowHeight) / 2)
            : finite(savedWindow.top, 0),
        0,
        Math.max(0, window.innerHeight - windowHeight)
    );

    const dialog = document.createElement('div');
    dialog.tabIndex = 0;
    dialog.style.cssText =
        'background:var(--comfy-menu-bg,#2a2a2a);' +
        'border:1px solid var(--border-color,#555);border-radius:8px;padding:16px;' +
        'box-shadow:0 4px 24px rgba(0,0,0,0.6);font-family:sans-serif;' +
        'color:var(--input-text,#e0e0e0);' +
        `position:absolute;left:${windowLeft}px;top:${windowTop}px;` +
        `width:${windowWidth}px;height:${windowHeight}px;` +
        'display:flex;flex-direction:column;box-sizing:border-box;outline:none;';

    function currentWindow() {
        return {
            left: finite(dialog.style.left, 0),
            top: finite(dialog.style.top, 0),
            width: finite(dialog.style.width, 780),
            height: finite(dialog.style.height, 560),
        };
    }

    const header = document.createElement('div');
    header.style.cssText = 'display:flex;align-items:center;justify-content:space-between;margin-bottom:12px;';
    const title = document.createElement('h3');
    title.textContent = '📂 Preset Manager';
    title.style.cssText = 'margin:0;font-size:15px;font-weight:600;';
    header.appendChild(title);
    header.appendChild(makeButton('✗ Close', close, true, true));
    dialog.appendChild(header);

    header.style.cursor = 'grab';
    header.addEventListener('pointerdown', (e) => {
        if (e.target.closest?.('button')) return;
        e.preventDefault();
        ignoreOverlayClick = true;
        const start = currentWindow();
        const startX = e.clientX;
        const startY = e.clientY;
        header.style.cursor = 'grabbing';
        const move = (ev) => {
            const left = clamp(
                start.left + ev.clientX - startX,
                0,
                Math.max(0, window.innerWidth - start.width)
            );
            const top = clamp(
                start.top + ev.clientY - startY,
                0,
                Math.max(0, window.innerHeight - start.height)
            );
            dialog.style.left = `${left}px`;
            dialog.style.top = `${top}px`;
            saveWindow(currentWindow());
        };
        const up = () => {
            document.removeEventListener('pointermove', move);
            document.removeEventListener('pointerup', up);
            header.style.cursor = 'grab';
            saveWindow(currentWindow());
            setTimeout(() => { ignoreOverlayClick = false; }, 0);
        };
        document.addEventListener('pointermove', move);
        document.addEventListener('pointerup', up);
    });

    const body = document.createElement('div');
    body.style.cssText = 'display:flex;gap:12px;flex:1;min-height:0;';

    const splitRatio = clamp(loadSetting(STORAGE_SPLIT, 300 / 780), 0.2, 0.65);
    const leftPane = document.createElement('div');
    leftPane.style.cssText =
        `width:${(splitRatio * 100).toFixed(2)}%;display:flex;flex-direction:column;gap:6px;min-height:0;`;
    const leftToolbar = document.createElement('div');
    leftToolbar.style.cssText = 'display:flex;align-items:center;gap:6px;height:26px;';
    const foldersLabel = document.createElement('div');
    foldersLabel.textContent = 'Folders';
    foldersLabel.style.cssText = 'flex:1;font-size:13px;font-weight:600;';
    leftToolbar.appendChild(foldersLabel);
    leftToolbar.appendChild(makeButton('＋ Folder', createFolder));
    leftPane.appendChild(leftToolbar);
    const folderList = document.createElement('div');
    folderList.style.cssText = PANEL_STYLE;
    leftPane.appendChild(folderList);
    body.appendChild(leftPane);

    const rightPane = document.createElement('div');
    rightPane.style.cssText = 'flex:1;display:flex;flex-direction:column;gap:6px;min-height:0;';

    const filterBar = document.createElement('div');
    filterBar.style.cssText = 'display:flex;align-items:center;gap:6px;height:26px;';
    const searchInput = document.createElement('input');
    searchInput.type = 'text';
    searchInput.placeholder = 'Filter name or text…';
    searchInput.style.cssText =
        'flex:1;min-width:0;height:26px;background:var(--comfy-input-bg,#1a1a1a);' +
        'color:var(--input-text,#e0e0e0);border:1px solid var(--border-color,#555);' +
        'border-radius:4px;padding:0 8px;font-size:12px;box-sizing:border-box;outline:none;';
    const clearFilterButton = makeButton('✕', () => {
        clearFilter();
        renderPresets();
    });
    const sortSelect = document.createElement('select');
    sortSelect.style.cssText =
        'height:26px;background:var(--comfy-input-bg,#1a1a1a);color:var(--input-text,#e0e0e0);' +
        'border:1px solid var(--border-color,#555);border-radius:4px;font-size:12px;outline:none;';
    for (const [value, label] of [['name', 'Name'], ['size', 'Text length']]) {
        const option = document.createElement('option');
        option.value = value;
        option.textContent = label;
        sortSelect.appendChild(option);
    }
    sortSelect.value = savedSort.mode;
    const directionButton = makeButton('↑', () => {
        sortAsc = !sortAsc;
        saveSort(sortMode, sortAsc);
        renderPresets();
    });
    filterBar.appendChild(searchInput);
    filterBar.appendChild(clearFilterButton);
    filterBar.appendChild(sortSelect);
    filterBar.appendChild(directionButton);
    rightPane.appendChild(filterBar);

    const listHeader = document.createElement('div');
    listHeader.style.cssText =
        'display:grid;grid-template-columns:1fr 64px;gap:4px;margin:0 5px;padding:0 6px;height:20px;' +
        'align-items:center;box-sizing:border-box;font-size:10px;opacity:0.55;' +
        'border-bottom:1px solid var(--border-color,#555);';
    const nameHeader = document.createElement('span');
    nameHeader.textContent = 'Name';
    const tokensHeader = document.createElement('span');
    tokensHeader.textContent = 'Tokens';
    tokensHeader.style.cssText = 'text-align:right;';
    listHeader.appendChild(nameHeader);
    listHeader.appendChild(tokensHeader);
    rightPane.appendChild(listHeader);

    const presetList = document.createElement('div');
    presetList.style.cssText = PANEL_STYLE + 'user-select:none;';
    rightPane.appendChild(presetList);
    body.appendChild(rightPane);

    const splitter = document.createElement('div');
    splitter.style.cssText =
        'width:7px;flex:none;cursor:col-resize;display:flex;align-items:center;justify-content:center;';
    const splitterLine = document.createElement('div');
    splitterLine.style.cssText =
        'width:2px;height:36px;border-radius:2px;background:var(--border-color,#555);';
    splitter.appendChild(splitterLine);
    body.insertBefore(splitter, rightPane);

    splitter.addEventListener('pointerdown', (e) => {
        e.preventDefault();
        ignoreOverlayClick = true;
        const rect = body.getBoundingClientRect();
        const reserved = 19;
        const minLeft = 180;
        const maxLeft = Math.max(minLeft, rect.width - reserved - 260);
        let pendingRatio = null;
        document.body.style.userSelect = 'none';
        const move = (ev) => {
            const left = clamp(ev.clientX - rect.left, minLeft, maxLeft);
            pendingRatio = left / Math.max(1, rect.width - reserved);
            leftPane.style.width = `${left}px`;
            saveSetting(STORAGE_SPLIT, pendingRatio);
        };
        const up = () => {
            document.removeEventListener('pointermove', move);
            document.removeEventListener('pointerup', up);
            document.body.style.userSelect = '';
            if (pendingRatio !== null) saveSetting(STORAGE_SPLIT, pendingRatio);
            setTimeout(() => { ignoreOverlayClick = false; }, 0);
        };
        document.addEventListener('pointermove', move);
        document.addEventListener('pointerup', up);
    });

    dialog.appendChild(body);

    const previewHeight = clamp(
        Math.min(loadSetting(STORAGE_PREVIEW, 112), windowHeight - MIN_UPPER_HEIGHT),
        60,
        Math.max(60, windowHeight - MIN_UPPER_HEIGHT)
    );
    const previewFont = clamp(loadSetting(STORAGE_FONT, 11), 10, 20);
    const previewPane = document.createElement('div');
    previewPane.style.cssText =
        `margin-top:8px;height:${previewHeight}px;box-sizing:border-box;` +
        'display:flex;flex-direction:column;gap:4px;' +
        'border:1px solid var(--border-color,#555);border-radius:4px;' +
        'background:var(--comfy-input-bg,#1a1a1a);padding:6px 8px;';

    const previewHeader = document.createElement('div');
    previewHeader.style.cssText = 'display:flex;align-items:center;gap:6px;flex:none;';
    const previewTitle = document.createElement('div');
    previewTitle.style.cssText =
        'flex:1;min-width:0;font-size:11px;font-weight:600;color:#9ecbff;' +
        'white-space:nowrap;overflow:hidden;text-overflow:ellipsis;';
    const fontControls = document.createElement('div');
    fontControls.style.cssText = 'display:flex;gap:2px;flex:none;';
    const fontMinus = makeButton('A−', () => setPreviewFont(previewFontValue - 1));
    const fontPlus = makeButton('A+', () => setPreviewFont(previewFontValue + 1));
    for (const button of [fontMinus, fontPlus]) {
        button.style.cssText += 'height:18px;padding:0 5px;font-size:10px;';
    }
    fontControls.appendChild(fontMinus);
    fontControls.appendChild(fontPlus);
    previewHeader.appendChild(previewTitle);
    previewHeader.appendChild(fontControls);
    previewPane.appendChild(previewHeader);

    let previewSplit = clamp(loadSetting(STORAGE_PREVIEW_SPLIT, 0.5), 0.15, 0.85);
    const previewFields = document.createElement('div');
    previewFields.style.cssText = 'flex:1;min-height:0;display:flex;flex-direction:column;gap:3px;';
    const systemLabel = document.createElement('div');
    systemLabel.textContent = 'System Prompt';
    const userLabel = document.createElement('div');
    userLabel.textContent = 'User Prompt Template';
    for (const label of [systemLabel, userLabel]) {
        label.style.cssText = 'font-size:10px;opacity:0.6;flex:none;';
    }
    const systemField = document.createElement('textarea');
    const userField = document.createElement('textarea');
    for (const field of [systemField, userField]) {
        field.style.cssText =
            'width:100%;min-height:0;resize:none;box-sizing:border-box;' +
            `font-family:inherit;font-size:${previewFont}px;line-height:1.35;` +
            'background:var(--comfy-input-bg,#1a1a1a);color:var(--input-text,#e0e0e0);' +
            'border:1px solid var(--border-color,#444);border-radius:3px;padding:4px 6px;';
        field.disabled = true;
    }
    const fieldsSplitter = document.createElement('div');
    fieldsSplitter.style.cssText =
        'flex:none;height:6px;cursor:row-resize;display:flex;align-items:center;justify-content:center;';
    const fieldsLine = document.createElement('div');
    fieldsLine.style.cssText = 'width:36px;height:2px;border-radius:2px;background:var(--border-color,#555);';
    fieldsSplitter.appendChild(fieldsLine);

    function applyPreviewSplit(ratio) {
        systemField.style.flex = `${ratio} 1 0`;
        userField.style.flex = `${1 - ratio} 1 0`;
    }
    applyPreviewSplit(previewSplit);

    previewFields.appendChild(systemLabel);
    previewFields.appendChild(systemField);
    previewFields.appendChild(fieldsSplitter);
    previewFields.appendChild(userLabel);
    previewFields.appendChild(userField);
    previewPane.appendChild(previewFields);

    fieldsSplitter.addEventListener('pointerdown', (e) => {
        e.preventDefault();
        ignoreOverlayClick = true;
        const startY = e.clientY;
        const startSystem = systemField.getBoundingClientRect().height;
        const total = Math.max(40, startSystem + userField.getBoundingClientRect().height);
        const minField = Math.min(20, total / 4);
        document.body.style.userSelect = 'none';
        const move = (ev) => {
            const systemHeight = clamp(startSystem + ev.clientY - startY, minField, total - minField);
            previewSplit = systemHeight / total;
            applyPreviewSplit(previewSplit);
            saveSetting(STORAGE_PREVIEW_SPLIT, previewSplit);
        };
        const up = () => {
            document.removeEventListener('pointermove', move);
            document.removeEventListener('pointerup', up);
            document.body.style.userSelect = '';
            saveSetting(STORAGE_PREVIEW_SPLIT, previewSplit);
            setTimeout(() => { ignoreOverlayClick = false; }, 0);
        };
        document.addEventListener('pointermove', move);
        document.addEventListener('pointerup', up);
    });

    dialog.appendChild(previewPane);

    const previewGrip = document.createElement('div');
    previewGrip.style.cssText =
        'flex:none;height:6px;margin-top:4px;cursor:row-resize;display:flex;align-items:center;justify-content:center;';
    const gripLine = document.createElement('div');
    gripLine.style.cssText = 'width:36px;height:2px;border-radius:2px;background:var(--border-color,#555);';
    previewGrip.appendChild(gripLine);
    dialog.insertBefore(previewGrip, previewPane);

    previewGrip.addEventListener('pointerdown', (e) => {
        e.preventDefault();
        ignoreOverlayClick = true;
        const startY = e.clientY;
        const startHeight = finite(previewPane.style.height, previewHeight);
        const maxHeight = Math.max(60, dialog.getBoundingClientRect().height - MIN_UPPER_HEIGHT);
        let pendingHeight = null;
        document.body.style.userSelect = 'none';
        const move = (ev) => {
            pendingHeight = clamp(startHeight + (startY - ev.clientY), 60, maxHeight);
            previewPane.style.height = `${pendingHeight}px`;
            saveSetting(STORAGE_PREVIEW, pendingHeight);
        };
        const up = () => {
            document.removeEventListener('pointermove', move);
            document.removeEventListener('pointerup', up);
            document.body.style.userSelect = '';
            if (pendingHeight !== null) saveSetting(STORAGE_PREVIEW, pendingHeight);
            setTimeout(() => { ignoreOverlayClick = false; }, 0);
        };
        document.addEventListener('pointermove', move);
        document.addEventListener('pointerup', up);
    });

    const statusEl = document.createElement('div');
    statusEl.style.cssText =
        'margin-top:8px;min-height:16px;max-height:54px;overflow:auto;' +
        'font-size:11px;color:#9ecbff;white-space:pre-wrap;word-break:break-word;';
    dialog.appendChild(statusEl);
    const bottomRow = document.createElement('div');
    bottomRow.style.cssText = 'display:flex;align-items:center;gap:8px;margin-top:4px;';
    const shortcutsEl = document.createElement('div');
    shortcutsEl.textContent =
        'Ctrl+click select · Shift+click range · Ctrl+A all · F2 rename · Del delete · ' +
        'Enter open · Alt+drag copy · Ctrl+S save · Ctrl+Shift+S save as · Esc close';
    shortcutsEl.style.cssText =
        'flex:1;min-width:0;font-size:10px;opacity:0.55;white-space:nowrap;' +
        'overflow:hidden;text-overflow:ellipsis;';
    const buttonPool = document.createElement('div');
    buttonPool.style.cssText = 'display:flex;gap:4px;flex:none;';
    const newButton = makeButton('New', () => createNewPreset());
    const revertButton = makeButton('Revert', () => revertPreview());
    const saveButton = makeButton('Save', () => savePreview());
    const saveAsButton = makeButton('Save As', () => savePreviewAs());
    for (const button of [newButton, revertButton, saveButton, saveAsButton]) {
        buttonPool.appendChild(button);
    }
    bottomRow.appendChild(shortcutsEl);
    bottomRow.appendChild(buttonPool);
    dialog.appendChild(bottomRow);

    const resizeHandles = [
        { id: 'n', cursor: 'ns-resize', box: 'left:0;right:0;top:0;height:6px;' },
        { id: 's', cursor: 'ns-resize', box: 'left:0;right:0;bottom:0;height:6px;' },
        { id: 'w', cursor: 'ew-resize', box: 'left:0;top:0;bottom:0;width:6px;' },
        { id: 'e', cursor: 'ew-resize', box: 'right:0;top:0;bottom:0;width:6px;' },
        { id: 'nw', cursor: 'nwse-resize', box: 'left:0;top:0;width:12px;height:12px;' },
        { id: 'ne', cursor: 'nesw-resize', box: 'right:0;top:0;width:12px;height:12px;' },
        { id: 'sw', cursor: 'nesw-resize', box: 'left:0;bottom:0;width:12px;height:12px;' },
        { id: 'se', cursor: 'nwse-resize', box: 'right:0;bottom:0;width:12px;height:12px;' },
    ];

    for (const handle of resizeHandles) {
        const el = document.createElement('div');
        el.style.cssText =
            `position:absolute;z-index:3;background:transparent;` +
            `cursor:${handle.cursor};${handle.box}`;
        dialog.appendChild(el);

        el.addEventListener('pointerdown', (e) => {
            e.preventDefault();
            e.stopPropagation();
            ignoreOverlayClick = true;
            const start = currentWindow();
            const startX = e.clientX;
            const startY = e.clientY;
            document.body.style.userSelect = 'none';
            const move = (ev) => {
                const dx = ev.clientX - startX;
                const dy = ev.clientY - startY;
                let left = start.left;
                let top = start.top;
                let width = start.width;
                let height = start.height;
                if (handle.id.includes('e')) width = start.width + dx;
                if (handle.id.includes('s')) height = start.height + dy;
                if (handle.id.includes('w')) { width = start.width - dx; left = start.left + dx; }
                if (handle.id.includes('n')) { height = start.height - dy; top = start.top + dy; }
                if (width < MIN_WINDOW_WIDTH) {
                    if (handle.id.includes('w')) left = start.left + start.width - MIN_WINDOW_WIDTH;
                    width = MIN_WINDOW_WIDTH;
                }
                if (height < MIN_WINDOW_HEIGHT) {
                    if (handle.id.includes('n')) top = start.top + start.height - MIN_WINDOW_HEIGHT;
                    height = MIN_WINDOW_HEIGHT;
                }
                left = clamp(left, 0, Math.max(0, window.innerWidth - MIN_WINDOW_WIDTH));
                top = clamp(top, 0, Math.max(0, window.innerHeight - MIN_WINDOW_HEIGHT));
                width = clamp(width, MIN_WINDOW_WIDTH, window.innerWidth - left);
                height = clamp(height, MIN_WINDOW_HEIGHT, window.innerHeight - top);
                dialog.style.left = `${left}px`;
                dialog.style.top = `${top}px`;
                dialog.style.width = `${width}px`;
                dialog.style.height = `${height}px`;
                previewPane.style.height = `${clamp(finite(previewPane.style.height, 112), 60, Math.max(60, height - MIN_UPPER_HEIGHT))}px`;
                saveWindow(currentWindow());
            };
            const up = () => {
                document.removeEventListener('pointermove', move);
                document.removeEventListener('pointerup', up);
                document.body.style.userSelect = '';
                saveWindow(currentWindow());
                setTimeout(() => { ignoreOverlayClick = false; }, 0);
            };
            document.addEventListener('pointermove', move);
            document.addEventListener('pointerup', up);
        });
    }

    overlay.appendChild(dialog);
    document.body.appendChild(overlay);
    dialog.focus();

    let folders = [];
    let presets = [];
    let selectedFolder = parentFolder(currentPath === 'None' ? '' : currentPath);
    let sizes = {};
    let previews = {};
    let searchNames = null;
    let sortMode = savedSort.mode;
    let sortAsc = savedSort.asc;
    let selected = new Set();
    let anchorName = null;
    let searchTimer = null;
    let dragNames = [];
    let dragAlt = false;
    let ignoreOverlayClick = false;
    let previewFontValue = previewFont;
    let previewName = null;
    let previewBaseline = { system_prompt: '', user_prompt_template: '' };

    function setStatus(text) {
        statusEl.textContent = text || '';
    }

    function clearFilter() {
        clearTimeout(searchTimer);
        searchInput.value = '';
        searchNames = null;
        setStatus('');
    }

    function setPreviewFont(size) {
        previewFontValue = clamp(size, 10, 20);
        systemField.style.fontSize = `${previewFontValue}px`;
        userField.style.fontSize = `${previewFontValue}px`;
        saveSetting(STORAGE_FONT, previewFontValue);
    }

    function isPreviewDirty() {
        return systemField.value !== previewBaseline.system_prompt ||
            userField.value !== previewBaseline.user_prompt_template;
    }

    function updateButtonStates() {
        const dirty = isPreviewDirty();
        setButtonEnabled(newButton, !dirty);
        setButtonEnabled(revertButton, dirty);
        setButtonEnabled(saveButton, dirty);
        setButtonEnabled(saveAsButton, dirty);
    }

    systemField.addEventListener('input', updateButtonStates);
    userField.addEventListener('input', updateButtonStates);

    function setPreviewEnabled(enabled) {
        systemField.disabled = !enabled;
        userField.disabled = !enabled;
        if (!enabled) {
            systemField.value = '';
            userField.value = '';
            previewBaseline = { system_prompt: '', user_prompt_template: '' };
            updateButtonStates();
        }
    }

    function setPreviewText(cfg) {
        previewBaseline = {
            system_prompt: cfg.system_prompt || '',
            user_prompt_template: cfg.user_prompt_template || ''
        };
        systemField.value = previewBaseline.system_prompt;
        userField.value = previewBaseline.user_prompt_template;
        updateButtonStates();
    }

    function ensurePreviewClean() {
        if (!isPreviewDirty()) return Promise.resolve(true);
        return new Promise(resolve => {
            showConfirmDialog('Unsaved changes', 'Discard unsaved changes to this preset?', () => {
                setPreviewText(previewBaseline);
                resolve(true);
            });
        });
    }

    async function updatePreview() {
        const name = singleSelected();
        if (!name) {
            previewName = null;
            previewTitle.textContent = selected.size > 1 ? `Preview — ${selected.size} selected` : 'Preview';
            setPreviewEnabled(false);
            return;
        }
        setPreviewEnabled(true);
        previewTitle.textContent = `Preview: ${name}`;
        systemField.value = '';
        userField.value = '';
        previewBaseline = { system_prompt: '', user_prompt_template: '' };
        updateButtonStates();
        try {
            const data = await fetchJson(
                `/simpleqwenvl/presets/get?name=${encodeURIComponent(name)}&type=prompt`
            );
            if (singleSelected() !== name) return;
            previewName = name;
            setPreviewText(data.config || {});
        } catch (e) {
            if (singleSelected() === name) setStatus(e.message || 'Preview failed');
        }
    }

    function revertPreview() {
        setPreviewText(previewBaseline);
        setStatus('Reverted unsaved changes');
    }

    async function savePreview() {
        if (!isPreviewDirty()) return;
        const name = previewName || singleSelected();
        if (!name) {
            setStatus('Select a preset first');
            return;
        }
        const config = {
            system_prompt: systemField.value,
            user_prompt_template: userField.value,
        };
        try {
            await postPreset('save', { type: 'prompt', name, config });
            setPreviewText(config);
            setStatus(`Saved ${name}`);
        } catch (e) {
            setStatus(e.message || 'Save failed');
        }
    }

    async function savePreviewAs() {
        if (!isPreviewDirty()) return;
        const current = previewName || singleSelected() || '';
        const idx = current.lastIndexOf('/');
        const defaultFolder = idx >= 0 ? current.slice(0, idx) : '';
        const defaultName = current ? `${leafName(current)} (copy1)` : 'New preset';
        let folders = [];
        try {
            const data = await fetchJson('/simpleqwenvl/presets/tree?type=prompt');
            folders = (data.folders || []).map(f => f.path || f);
        } catch (e) {
            console.error(e);
        }
        showSaveAsDialog('Save preset as', defaultName, folders, defaultFolder, async (name, folder) => {
            const fullName = folder ? `${folder}/${name}` : name;
            const config = {
                system_prompt: systemField.value,
                user_prompt_template: userField.value,
            };
            try {
                await postPreset('save', { type: 'prompt', name: fullName, config });
                selected = new Set([fullName]);
                anchorName = fullName;
                previewName = fullName;
                setPreviewText(config);
                await refresh();
                setStatus(`Saved as ${fullName}`);
            } catch (e) {
                setStatus(e.message || 'Save As failed');
            }
        });
    }

    function uniqueNewName(baseName) {
        const leaf = baseName.trim() || 'New preset';
        const exists = candidate => presets.includes(
            selectedFolder ? `${selectedFolder}/${candidate}` : candidate
        );
        if (!exists(leaf)) return leaf;
        let index = 1;
        while (exists(`${leaf} (${index})`)) index++;
        return `${leaf} (${index})`;
    }

    function createNewPreset() {
        showPromptDialog('New preset', uniqueNewName('New preset'), async (value) => {
            const leaf = uniqueNewName(value);
            const name = selectedFolder ? `${selectedFolder}/${leaf}` : leaf;
            try {
                await postPreset('save', {
                    type: 'prompt',
                    name,
                    config: { system_prompt: '', user_prompt_template: '' },
                });
                selected = new Set([name]);
                anchorName = name;
                await refresh();
                systemField.focus();
                setStatus(`Created ${name}`);
            } catch (e) {
                setStatus(e.message || 'Create failed');
            }
        });
    }

    function close() {
        saveWindow(currentWindow());
        if (document.body.contains(overlay)) document.body.removeChild(overlay);
    }

    function rowStyle(active, grid = false) {
        return 'height:24px;line-height:24px;padding:0 6px;border-radius:3px;cursor:pointer;' +
            'font-size:12px;white-space:nowrap;overflow:hidden;' +
            (grid
                ? 'display:grid;grid-template-columns:1fr 64px;align-items:center;gap:4px;'
                : 'display:flex;align-items:center;justify-content:space-between;gap:4px;') +
            `background:${active ? '#4a90e2' : 'transparent'};` +
            `color:${active ? '#fff' : 'var(--input-text,#e0e0e0)'};`;
    }

    function row(text, active, onClick, count) {
        const el = document.createElement('div');
        el.style.cssText = rowStyle(active);
        const label = document.createElement('span');
        label.textContent = text;
        label.style.cssText = 'flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;';
        if (count !== undefined) {
            const badge = document.createElement('span');
            badge.textContent = ` ${count}`;
            badge.style.cssText = 'margin-left:6px;font-size:10px;opacity:0.5;';
            label.appendChild(badge);
        }
        el.appendChild(label);
        el.addEventListener('click', (e) => { e.stopPropagation(); onClick(); });
        return el;
    }

    function makeDropTarget(el, folderPath) {
        el.addEventListener('dragover', (e) => {
            if (!dragNames.length) return;
            e.preventDefault();
            e.dataTransfer.dropEffect = e.altKey || dragAlt ? 'copy' : 'move';
            el.style.outline = '1px solid #4a90e2';
        });
        el.addEventListener('dragleave', () => { el.style.outline = ''; });
        el.addEventListener('drop', (e) => {
            if (!dragNames.length) return;
            e.preventDefault();
            el.style.outline = '';
            let names = dragNames;
            try {
                const stored = JSON.parse(e.dataTransfer.getData('text/plain'));
                if (Array.isArray(stored) && stored.length) names = stored;
            } catch { /* используем dragNames */ }
            handleDrop(names, folderPath, e.altKey || dragAlt);
        });
    }

    function visiblePresets() {
        let list = presets.filter(name => parentFolder(name) === selectedFolder);
        if (searchNames) list = list.filter(name => searchNames.has(name));
        const key = name => sortMode === 'size' ? (sizes[name] || 0) : name.toLowerCase();
        list = [...list].sort((a, b) => {
            const ka = key(a);
            const kb = key(b);
            const cmp = ka < kb ? -1 : ka > kb ? 1 : 0;
            return sortAsc ? cmp : -cmp;
        });
        return list;
    }

    function singleSelected() {
        return selected.size === 1 ? [...selected][0] : null;
    }

    function updatePresetHighlights() {
        for (const el of presetList.querySelectorAll('[data-preset-name]')) {
            const active = selected.has(el.dataset.presetName);
            el.style.background = active ? '#4a90e2' : 'transparent';
            el.style.color = active ? '#fff' : 'var(--input-text,#e0e0e0)';
        }
    }

    function renderFolders() {
        folderList.replaceChildren();
        const root = row('📁 Root', selectedFolder === '', async () => {
            if (!await ensurePreviewClean()) return;
            selectedFolder = '';
            selected.clear();
            anchorName = null;
            clearFilter();
            renderFolders();
            renderPresets();
            updatePreview();
        }, presets.filter(name => parentFolder(name) === '').length);
        makeDropTarget(root, '');
        folderList.appendChild(root);

        for (const folder of folders) {
            const el = row(`📂 ${leafName(folder.path)}`, selectedFolder === folder.path, async () => {
                if (!await ensurePreviewClean()) return;
                selectedFolder = folder.path;
                selected.clear();
                anchorName = null;
                clearFilter();
                renderFolders();
                renderPresets();
                updatePreview();
            }, presets.filter(name => parentFolder(name) === folder.path).length);
            el.style.paddingLeft = `${6 + (folder.depth + 1) * 14}px`;
            makeDropTarget(el, folder.path);

            const actions = document.createElement('span');
            actions.style.cssText = 'display:flex;gap:2px;flex:none;';
            const renameBtn = makeButton('✏️', () => renameFolder(folder.path));
            const deleteBtn = makeButton('🗑️', () => removeFolder(folder.path), true);
            renameBtn.style.cssText += 'height:20px;padding:0 5px;';
            deleteBtn.style.cssText += 'height:20px;padding:0 5px;';
            actions.appendChild(renameBtn);
            actions.appendChild(deleteBtn);
            el.appendChild(actions);
            folderList.appendChild(el);
        }
    }

    function renderPresets() {
        const visible = visiblePresets();
        const total = presets.filter(name => parentFolder(name) === selectedFolder).length;
        const count = searchNames ? `${visible.length} / ${total}` : `${visible.length}`;
        title.textContent = `📂 Preset Manager — ${selectedFolder || 'Root'} (${count})`;
        directionButton.textContent = sortMode === 'size' ? (sortAsc ? '↑ Short' : '↓ Long') : (sortAsc ? '↑ A-Z' : '↓ Z-A');

        presetList.replaceChildren();
        if (!visible.length) {
            const empty = document.createElement('div');
            empty.textContent = 'No presets in this folder';
            empty.style.cssText = 'padding:8px;font-size:12px;opacity:0.7;';
            presetList.appendChild(empty);
            return;
        }
        for (const name of visible) {
            const el = document.createElement('div');
            el.style.cssText = rowStyle(selected.has(name), true);
            const nameCell = document.createElement('span');
            nameCell.textContent = leafName(name);
            nameCell.style.cssText = 'overflow:hidden;text-overflow:ellipsis;white-space:nowrap;';
            const tokenCell = document.createElement('span');
            tokenCell.textContent = `~${Math.ceil((sizes[name] || 0) / 4)} tok`;
            tokenCell.style.cssText = 'text-align:right;opacity:0.6;font-size:11px;white-space:nowrap;';
            el.appendChild(nameCell);
            el.appendChild(tokenCell);
            el.addEventListener('click', async (e) => {
                e.stopPropagation();
                const unchanged = !e.ctrlKey && !e.metaKey && !e.shiftKey &&
                    selected.size === 1 && singleSelected() === name;
                if (!unchanged && !await ensurePreviewClean()) return;
                if (e.ctrlKey || e.metaKey) {
                    if (selected.has(name)) selected.delete(name);
                    else selected.add(name);
                    anchorName = name;
                } else if (e.shiftKey) {
                    const anchorIdx = visible.indexOf(anchorName);
                    const idx = visible.indexOf(name);
                    if (anchorIdx < 0) {
                        selected = new Set([name]);
                        anchorName = name;
                    } else {
                        const from = Math.min(anchorIdx, idx);
                        const to = Math.max(anchorIdx, idx);
                        selected = new Set(visible.slice(from, to + 1));
                    }
                } else {
                    selected = new Set([name]);
                    anchorName = name;
                }
                updatePresetHighlights();
                if (selected.size > 1) setStatus(`${selected.size} presets selected`);
                else setStatus('');
                updatePreview();
            });
            el.dataset.presetName = name;
            el.title = `${name}\n${previews[name] || ''}`;
            el.draggable = true;
            el.addEventListener('dragstart', (e) => {
                dragNames = selected.size > 1 && selected.has(name) ? [...selected] : [name];
                if (dragNames.length === 1) {
                    selected = new Set([name]);
                    anchorName = name;
                }
                dragAlt = e.altKey;
                e.dataTransfer.setData('text/plain', JSON.stringify(dragNames));
                e.dataTransfer.effectAllowed = dragAlt ? 'copy' : 'move';
                el.style.opacity = '0.5';
            });
            el.addEventListener('dragend', () => {
                dragNames = [];
                dragAlt = false;
                el.style.opacity = '';
            });
            presetList.appendChild(el);
        }
    }

    presetList.addEventListener('click', async (e) => {
        if (e.target !== presetList) return;
        if (!await ensurePreviewClean()) return;
        selected.clear();
        anchorName = null;
        renderPresets();
        updatePreview();
    });

    searchInput.addEventListener('input', () => {
        clearTimeout(searchTimer);
        searchTimer = setTimeout(async () => {
            const query = searchInput.value.trim();
            if (!query) {
                searchNames = null;
                renderPresets();
                setStatus('');
                return;
            }
            try {
                const data = await fetchJson(
                    `/simpleqwenvl/presets/search?type=prompt&q=${encodeURIComponent(query)}`
                );
                if (searchInput.value.trim() !== query) return;
                searchNames = new Set(data.names || []);
                renderPresets();
                setStatus(`Filter: ${searchNames.size} match(es)`);
            } catch (e) {
                setStatus(e.message || 'Filter failed');
            }
        }, 200);
    });

    sortSelect.addEventListener('change', () => {
        sortMode = sortSelect.value;
        saveSort(sortMode, sortAsc);
        renderPresets();
    });

    async function refresh() {
        if (isPreviewDirty()) setPreviewText(previewBaseline);
        const tree = await fetchJson('/simpleqwenvl/presets/tree?type=prompt');
        folders = tree.folders || [];
        presets = (tree.presets || []).filter(name => name !== 'None');
        sizes = tree.sizes || {};
        previews = tree.previews || {};
        if (selectedFolder && !folders.some(f => f.path === selectedFolder)) selectedFolder = '';
        for (const name of [...selected]) {
            if (!presets.includes(name)) selected.delete(name);
        }
        if (anchorName && !selected.has(anchorName)) anchorName = null;
        if (searchNames) {
            searchNames = new Set([...searchNames].filter(name => presets.includes(name)));
        }
        renderFolders();
        renderPresets();
        updatePreview();
        onPresetsChanged?.(tree.presets || ['None']);
    }

    function guard(callback) {
        return async (...args) => {
            try {
                await callback(...args);
            } catch (e) {
                console.error(e);
                setStatus(e.message || 'Operation failed');
            }
        };
    }

    function createFolder() {
        const base = selectedFolder ? `${selectedFolder}/New folder` : 'New folder';
        showPromptDialog('Create folder', base, guard(async (path) => {
            await postPreset('folder/create', { path });
            selectedFolder = path.replace(/\\/g, '/').split('/').filter(Boolean).join('/');
            await refresh();
            setStatus(`Created folder ${selectedFolder}`);
        }));
    }

    function renameFolder(path) {
        showPromptDialog('Rename folder', path, guard(async (newPath) => {
            await postPreset('folder/rename', { old_path: path, new_path: newPath });
            if (selectedFolder === path || selectedFolder.startsWith(`${path}/`)) {
                selectedFolder = newPath + selectedFolder.slice(path.length);
            }
            await refresh();
            setStatus(`Renamed folder to ${newPath}`);
        }));
    }

    function removeFolder(path) {
        const children = presets.filter(name => name.startsWith(`${path}/`));
        const subfolders = folders.filter(f => f.path.startsWith(`${path}/`)).length;
        const finish = async (mode) => {
            const result = await postPreset('folder/delete', { path, mode });
            if (selectedFolder === path || selectedFolder.startsWith(`${path}/`)) selectedFolder = '';
            selected.clear();
            await refresh();
            if (result.skipped?.length) {
                setStatus(`Not moved (name conflict in Root), deleted with the folder:\n${result.skipped.join('\n')}`);
            } else {
                setStatus(`Folder ${path} deleted (${result.deleted_presets?.length || 0} preset(s))`);
            }
        };
        if (!children.length && !subfolders) {
            showConfirmDialog('Delete folder', `Delete folder "${path}"?`, guard(() => finish('empty')));
            return;
        }
        showFolderDeleteDialog(path, children, subfolders, guard(finish));
    }

    function openPreset(name = singleSelected()) {
        if (!name) {
            setStatus('Select a single preset to open');
            return;
        }
        onSelect?.(name);
        close();
    }

    function renamePreset(name = singleSelected()) {
        if (!name) {
            setStatus('Select a single preset to rename');
            return;
        }
        const parent = parentFolder(name);
        const leaf = leafName(name);
        showPromptDialog('Rename preset', leaf, guard(async (value) => {
            const newLeaf = value.trim().split('/').filter(Boolean).pop() || '';
            if (!newLeaf || newLeaf === leaf) return;
            const newName = parent ? `${parent}/${newLeaf}` : newLeaf;
            const cfg = await fetchJson(`/simpleqwenvl/presets/get?name=${encodeURIComponent(name)}&type=prompt`);
            await postPreset('rename', {
                type: 'prompt',
                old_name: name,
                new_name: newName,
                config: cfg.config || {},
            });
            selected.clear();
            await refresh();
            setStatus(`Renamed preset to ${newLeaf}`);
        }));
    }

    function deleteSelected() {
        const names = [...selected];
        if (!names.length) {
            setStatus('Select presets to delete');
            return;
        }
        const preview = names.slice(0, 5).join('\n');
        const more = names.length > 5 ? `\n… and ${names.length - 5} more` : '';
        showConfirmDialog(
            'Delete presets',
            `Delete ${names.length} preset(s)?\n${preview}${more}`,
            guard(async () => {
                for (const name of names) {
                    await postPreset('delete', { type: 'prompt', name });
                }
                selected.clear();
                anchorName = null;
                await refresh();
                setStatus(`Deleted ${names.length} preset(s)`);
            })
        );
    }

    function copyName(name, folderPath, used) {
        const rawLeaf = leafName(name);
        const match = rawLeaf.match(/^(.*) \(copy(\d+)\)$/);
        const base = match ? match[1] : rawLeaf;
        let index = match ? Number(match[2]) + 1 : 1;
        let leaf;
        let full;
        do {
            leaf = `${base} (copy${index++})`;
            full = folderPath ? `${folderPath}/${leaf}` : leaf;
        } while (used.has(full));
        return full;
    }

    function handleDrop(names, targetFolder, alt) {
        const todo = alt ? names : names.filter(name => parentFolder(name) !== targetFolder);
        if (!todo.length) {
            setStatus('Nothing to move');
            return;
        }
        guard(async () => {
            const used = new Set(presets);
            let done = 0;
            for (const name of todo) {
                let newName;
                if (alt) {
                    newName = copyName(name, targetFolder, used);
                } else {
                    const leaf = leafName(name);
                    newName = targetFolder ? `${targetFolder}/${leaf}` : leaf;
                    if (used.has(newName)) {
                        setStatus(`Skipped "${name}": "${newName}" already exists`);
                        continue;
                    }
                }
                used.add(newName);
                const cfg = await fetchJson(
                    `/simpleqwenvl/presets/get?name=${encodeURIComponent(name)}&type=prompt`
                );
                if (alt) {
                    await postPreset('save', { type: 'prompt', name: newName, config: cfg.config || {} });
                } else {
                    await postPreset('rename', {
                        type: 'prompt',
                        old_name: name,
                        new_name: newName,
                        config: cfg.config || {},
                    });
                }
                done++;
            }
            selected.clear();
            anchorName = null;
            await refresh();
            setStatus(`${alt ? 'Copied' : 'Moved'} ${done} preset(s) → ${targetFolder || 'Root'}`);
        })();
    }

    presetList.addEventListener('dblclick', (e) => {
        const target = e.target.closest?.('[data-preset-name]');
        if (!target) return;
        openPreset(target.dataset.presetName);
    });

    presetList.addEventListener('contextmenu', async (e) => {
        const target = e.target.closest?.('[data-preset-name]');
        if (!target) return;
        e.preventDefault();
        const name = target.dataset.presetName;
        if (!selected.has(name)) {
            if (!await ensurePreviewClean()) return;
            selected = new Set([name]);
            anchorName = name;
            renderPresets();
            updatePreview();
        }
        const items = [];
        if (selected.size === 1) {
            items.push({ label: 'Open', action: () => openPreset(name) });
            items.push({ label: 'Rename', action: () => renamePreset(name) });
        }
        items.push({ label: 'Delete', action: deleteSelected });
        showContextMenu(e.clientX, e.clientY, items);
    });

    dialog.addEventListener('keydown', async (e) => {
        const key = e.key.toLowerCase();
        if ((e.ctrlKey || e.metaKey) && key === 's') {
            e.preventDefault();
            if (e.shiftKey) savePreviewAs();
            else savePreview();
            return;
        }
        const tag = e.target?.tagName;
        if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA' || tag === 'BUTTON') return;
        if (e.ctrlKey || e.metaKey) {
            if (key === 'a') {
                e.preventDefault();
                if (!await ensurePreviewClean()) return;
                selected = new Set(visiblePresets());
                renderPresets();
                updatePreview();
                setStatus(`${selected.size} presets selected`);
            }
            return;
        }
        if (e.key === 'Escape') {
            e.preventDefault();
            close();
        } else if (e.key === 'F2') {
            e.preventDefault();
            renamePreset();
        } else if (e.key === 'Delete') {
            e.preventDefault();
            deleteSelected();
        } else if (e.key === 'Enter') {
            e.preventDefault();
            openPreset();
        }
    });

    overlay.addEventListener('click', (e) => {
        if (e.target !== overlay) return;
        if (ignoreOverlayClick) {
            ignoreOverlayClick = false;
            return;
        }
        close();
    });

    updateButtonStates();
    refresh().catch(e => {
        console.error(e);
        setStatus(e.message || 'Failed to load preset folders');
    });
}
