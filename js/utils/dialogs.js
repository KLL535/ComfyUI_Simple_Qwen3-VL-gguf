// js/utils/dialogs.js

// =========================================================================
// showConfirmDialog
// =========================================================================

export function showConfirmDialog(title, message, onConfirm) {
    const overlay = document.createElement('div');
    overlay.style.cssText =
        'position:fixed;top:0;left:0;width:100%;height:100%;' +
        'background:rgba(0,0,0,0.55);z-index:10000;' +
        'display:flex;align-items:center;justify-content:center;';

    const dialog = document.createElement('div');
    dialog.style.cssText =
        'background:var(--comfy-menu-bg,#2a2a2a);' +
        'border:1px solid var(--border-color,#555);' +
        'border-radius:8px;padding:20px;' +
        'min-width:400px;max-width:600px;' +
        'box-shadow:0 4px 24px rgba(0,0,0,0.6);' +
        'font-family:sans-serif;';

    const titleEl = document.createElement('h3');
    titleEl.textContent = title;
    titleEl.style.cssText =
        'margin:0 0 14px 0;' +
        'color:var(--input-text,#fff);' +
        'font-size:14px;font-weight:600;';

    const msgEl = document.createElement('div');
    msgEl.textContent = message;
    msgEl.style.cssText =
        'color:var(--input-text,#e0e0e0);' +
        'font-size:13px;line-height:1.45;' +
        'word-break:break-word;';

    const buttonRow = document.createElement('div');
    buttonRow.style.cssText =
        'margin-top:14px;display:flex;gap:8px;justify-content:flex-end;';

    const baseBtnStyle =
        'height:28px;padding:0 16px;' +
        'background:var(--comfy-input-bg,#333);' +
        'color:var(--input-text,#e0e0e0);' +
        'border:1px solid var(--border-color,#555);' +
        'border-radius:4px;cursor:pointer;' +
        'font-size:12px;font-family:sans-serif;' +
        'display:inline-flex;align-items:center;justify-content:center;' +
        'line-height:1;white-space:nowrap;outline:none;';

    const makeButton = (label, onClick, danger=false) => {
        const btn = document.createElement('button');
        btn.textContent = label;
        btn.style.cssText = baseBtnStyle;
        btn.addEventListener('mouseenter', () => {
            btn.style.background = danger ? '#e74c3c' : '#4a90e2';
            btn.style.color = '#fff';
            btn.style.borderColor = danger ? '#e74c3c' : '#4a90e2';
        });
        btn.addEventListener('mouseleave', () => {
            btn.style.background = 'var(--comfy-input-bg,#333)';
            btn.style.color = 'var(--input-text,#e0e0e0)';
            btn.style.borderColor = 'var(--border-color,#555)';
        });
        btn.addEventListener('click', (e) => { e.stopPropagation(); onClick(); });
        return btn;
    };

    const closeDialog = () => {
        if (document.body.contains(overlay)) document.body.removeChild(overlay);
    };

    const submit = () => {
        closeDialog();
        onConfirm();
    };

    buttonRow.appendChild(makeButton('✓ OK', submit, true));
    buttonRow.appendChild(makeButton('✗ Cancel', closeDialog));

    dialog.appendChild(titleEl);
    dialog.appendChild(msgEl);
    dialog.appendChild(buttonRow);
    overlay.appendChild(dialog);
    document.body.appendChild(overlay);

    // фокус на Cancel — безопаснее по умолчанию для деструктивного действия
    const cancelBtn = buttonRow.querySelector('button');
    if (cancelBtn) cancelBtn.focus();

    overlay.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') { e.preventDefault(); submit(); }
        else if (e.key === 'Escape') { e.preventDefault(); closeDialog(); }
    });

    overlay.addEventListener('click', (e) => {
        if (e.target === overlay) closeDialog();
    });
}

// =========================================================================
// SaveAsDialog — имя пресета + выбор папки
// =========================================================================

export function showSaveAsDialog(title, defaultName, folders, defaultFolder, onConfirm) {
    const overlay = document.createElement('div');
    overlay.style.cssText =
        'position:fixed;top:0;left:0;width:100%;height:100%;' +
        'background:rgba(0,0,0,0.55);z-index:10000;' +
        'display:flex;align-items:center;justify-content:center;';

    const dialog = document.createElement('div');
    dialog.style.cssText =
        'background:var(--comfy-menu-bg,#2a2a2a);' +
        'border:1px solid var(--border-color,#555);' +
        'border-radius:8px;padding:20px;' +
        'min-width:400px;max-width:600px;' +
        'box-shadow:0 4px 24px rgba(0,0,0,0.6);' +
        'font-family:sans-serif;';

    const titleEl = document.createElement('h3');
    titleEl.textContent = title;
    titleEl.style.cssText = 'margin:0 0 14px 0;color:var(--input-text,#fff);font-size:14px;font-weight:600;';

    const input = document.createElement('input');
    input.type = 'text';
    input.value = defaultName || '';
    input.style.cssText =
        'width:100%;height:32px;background:var(--comfy-input-bg,#1a1a1a);' +
        'color:var(--input-text,#e0e0e0);border:1px solid var(--border-color,#444);' +
        'border-radius:4px;padding:0 10px;font-size:13px;box-sizing:border-box;outline:none;';
    input.addEventListener('focus', () => { input.style.borderColor = '#4a90e2'; });
    input.addEventListener('blur', () => { input.style.borderColor = 'var(--border-color,#444)'; });

    const folderLabel = document.createElement('div');
    folderLabel.textContent = 'Folder';
    folderLabel.style.cssText = 'margin:12px 0 6px;color:var(--input-text,#e0e0e0);font-size:12px;';

    const select = document.createElement('select');
    select.style.cssText =
        'width:100%;height:32px;background:var(--comfy-input-bg,#1a1a1a);' +
        'color:var(--input-text,#e0e0e0);border:1px solid var(--border-color,#444);' +
        'border-radius:4px;padding:0 8px;font-size:13px;box-sizing:border-box;outline:none;';

    const rootOption = document.createElement('option');
    rootOption.value = '';
    rootOption.textContent = '<Root>';
    select.appendChild(rootOption);
    for (const path of folders) {
        const option = document.createElement('option');
        option.value = path;
        option.textContent = path;
        select.appendChild(option);
    }
    select.value = defaultFolder || '';
    if (select.value !== (defaultFolder || '')) select.value = '';

    const buttonRow = document.createElement('div');
    buttonRow.style.cssText = 'margin-top:14px;display:flex;gap:8px;justify-content:flex-end;';

    const makeButton = (label, onClick) => {
        const btn = document.createElement('button');
        btn.textContent = label;
        btn.style.cssText =
            'height:28px;padding:0 16px;background:var(--comfy-input-bg,#333);' +
            'color:var(--input-text,#e0e0e0);border:1px solid var(--border-color,#555);' +
            'border-radius:4px;cursor:pointer;font-size:12px;font-family:sans-serif;' +
            'display:inline-flex;align-items:center;justify-content:center;line-height:1;' +
            'white-space:nowrap;outline:none;';
        btn.addEventListener('mouseenter', () => {
            btn.style.background = '#4a90e2';
            btn.style.color = '#fff';
            btn.style.borderColor = '#4a90e2';
        });
        btn.addEventListener('mouseleave', () => {
            btn.style.background = 'var(--comfy-input-bg,#333)';
            btn.style.color = 'var(--input-text,#e0e0e0)';
            btn.style.borderColor = 'var(--border-color,#555)';
        });
        btn.addEventListener('click', (e) => { e.stopPropagation(); onClick(); });
        return btn;
    };

    const closeDialog = () => {
        if (document.body.contains(overlay)) document.body.removeChild(overlay);
    };
    const submit = () => {
        const name = input.value.trim().split('/').filter(Boolean).pop() || '';
        if (!name || name === "None") return;
        closeDialog();
        onConfirm(name, select.value);
    };

    buttonRow.appendChild(makeButton('✓ OK', submit));
    buttonRow.appendChild(makeButton('✗ Cancel', closeDialog));

    dialog.appendChild(titleEl);
    dialog.appendChild(input);
    dialog.appendChild(folderLabel);
    dialog.appendChild(select);
    dialog.appendChild(buttonRow);
    overlay.appendChild(dialog);
    document.body.appendChild(overlay);

    input.focus();
    input.select();

    input.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') { e.preventDefault(); submit(); }
        else if (e.key === 'Escape') { e.preventDefault(); closeDialog(); }
    });
    select.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') { e.preventDefault(); closeDialog(); }
    });
    overlay.addEventListener('click', (e) => {
        if (e.target === overlay) closeDialog();
    });
}

// =========================================================================
// PromptDialog
// =========================================================================

export function showPromptDialog(title, defaultValue, onConfirm) {
    const overlay = document.createElement('div');
    overlay.style.cssText =
        'position:fixed;top:0;left:0;width:100%;height:100%;' +
        'background:rgba(0,0,0,0.55);z-index:10000;' +
        'display:flex;align-items:center;justify-content:center;';

    const dialog = document.createElement('div');
    dialog.style.cssText =
        'background:var(--comfy-menu-bg,#2a2a2a);' +
        'border:1px solid var(--border-color,#555);' +
        'border-radius:8px;padding:20px;' +
        'min-width:400px;max-width:600px;' +
        'box-shadow:0 4px 24px rgba(0,0,0,0.6);' +
        'font-family:sans-serif;';

    const titleEl = document.createElement('h3');
    titleEl.textContent = title;
    titleEl.style.cssText =
        'margin:0 0 14px 0;' +
        'color:var(--input-text,#fff);' +
        'font-size:14px;font-weight:600;';

    const input = document.createElement('input');
    input.type = 'text';
    input.value = defaultValue || '';
    input.style.cssText =
        'width:100%;height:32px;' +
        'background:var(--comfy-input-bg,#1a1a1a);' +
        'color:var(--input-text,#e0e0e0);' +
        'border:1px solid var(--border-color,#444);' +
        'border-radius:4px;padding:0 10px;' +
        'font-size:13px;box-sizing:border-box;outline:none;';
    input.addEventListener('focus', () => { input.style.borderColor = '#4a90e2'; });
    input.addEventListener('blur', () => { input.style.borderColor = 'var(--border-color,#444)'; });

    const buttonRow = document.createElement('div');
    buttonRow.style.cssText =
        'margin-top:14px;display:flex;gap:8px;justify-content:flex-end;';

    const baseBtnStyle =
        'height:28px;padding:0 16px;' +
        'background:var(--comfy-input-bg,#333);' +
        'color:var(--input-text,#e0e0e0);' +
        'border:1px solid var(--border-color,#555);' +
        'border-radius:4px;cursor:pointer;' +
        'font-size:12px;font-family:sans-serif;' +
        'display:inline-flex;align-items:center;justify-content:center;' +
        'line-height:1;white-space:nowrap;outline:none;';

    const makeButton = (label, onClick) => {
        const btn = document.createElement('button');
        btn.textContent = label;
        btn.style.cssText = baseBtnStyle;
        btn.addEventListener('mouseenter', () => {
            btn.style.background = '#4a90e2';
            btn.style.color = '#fff';
            btn.style.borderColor = '#4a90e2';
        });
        btn.addEventListener('mouseleave', () => {
            btn.style.background = 'var(--comfy-input-bg,#333)';
            btn.style.color = 'var(--input-text,#e0e0e0)';
            btn.style.borderColor = 'var(--border-color,#555)';
        });
        btn.addEventListener('click', (e) => { e.stopPropagation(); onClick(); });
        return btn;
    };

    const closeDialog = () => {
        if (document.body.contains(overlay)) document.body.removeChild(overlay);
    };

    const submit = () => {
        const val = input.value.trim();
        if (!val) return;
        closeDialog();
        onConfirm(val);
    };

    buttonRow.appendChild(makeButton('✓ OK', submit));
    buttonRow.appendChild(makeButton('✗ Cancel', closeDialog));

    dialog.appendChild(titleEl);
    dialog.appendChild(input);
    dialog.appendChild(buttonRow);
    overlay.appendChild(dialog);
    document.body.appendChild(overlay);

    input.focus();
    input.select();

    input.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') { e.preventDefault(); submit(); }
        else if (e.key === 'Escape') { e.preventDefault(); closeDialog(); }
    });

    overlay.addEventListener('click', (e) => {
        if (e.target === overlay) closeDialog();
    });
}

// =========================================================================
// FolderDeleteDialog — удаление непустой папки
// =========================================================================

export function showFolderDeleteDialog(path, presets, subfolderCount, onAction) {
    const overlay = document.createElement('div');
    overlay.style.cssText =
        'position:fixed;top:0;left:0;width:100%;height:100%;' +
        'background:rgba(0,0,0,0.55);z-index:10000;' +
        'display:flex;align-items:center;justify-content:center;';

    const dialog = document.createElement('div');
    dialog.style.cssText =
        'background:var(--comfy-menu-bg,#2a2a2a);' +
        'border:1px solid var(--border-color,#555);border-radius:8px;padding:20px;' +
        'min-width:420px;max-width:620px;box-shadow:0 4px 24px rgba(0,0,0,0.6);' +
        'font-family:sans-serif;color:var(--input-text,#e0e0e0);';

    const titleEl = document.createElement('h3');
    titleEl.textContent = 'Delete folder';
    titleEl.style.cssText = 'margin:0 0 12px 0;font-size:14px;font-weight:600;';

    const msgEl = document.createElement('div');
    const shown = presets.slice(0, 8).map(name => `• ${name}`).join('\n');
    const more = presets.length > 8 ? `\n… and ${presets.length - 8} more` : '';
    const foldersText = subfolderCount ? `\nSubfolders: ${subfolderCount}` : '';
    msgEl.textContent =
        `Folder "${path}" is not empty.\n${presets.length} preset(s):\n${shown}${more}${foldersText}\n\n` +
        'Move presets to Root skips presets whose name is already taken in Root.';
    msgEl.style.cssText =
        'font-size:12px;line-height:1.5;white-space:pre-wrap;word-break:break-word;' +
        'max-height:220px;overflow:auto;background:var(--comfy-input-bg,#1a1a1a);' +
        'border:1px solid var(--border-color,#444);border-radius:4px;padding:10px;';

    const buttonRow = document.createElement('div');
    buttonRow.style.cssText = 'margin-top:14px;display:flex;gap:8px;justify-content:flex-end;';

    const makeButton = (label, onClick, danger = false) => {
        const btn = document.createElement('button');
        btn.textContent = label;
        btn.style.cssText =
            'height:28px;padding:0 12px;background:var(--comfy-input-bg,#333);' +
            'color:var(--input-text,#e0e0e0);border:1px solid var(--border-color,#555);' +
            'border-radius:4px;cursor:pointer;font-size:12px;font-family:sans-serif;' +
            'display:inline-flex;align-items:center;justify-content:center;line-height:1;' +
            'white-space:nowrap;outline:none;';
        btn.addEventListener('mouseenter', () => {
            btn.style.background = danger ? '#e74c3c' : '#4a90e2';
            btn.style.color = '#fff';
            btn.style.borderColor = danger ? '#e74c3c' : '#4a90e2';
        });
        btn.addEventListener('mouseleave', () => {
            btn.style.background = 'var(--comfy-input-bg,#333)';
            btn.style.color = 'var(--input-text,#e0e0e0)';
            btn.style.borderColor = 'var(--border-color,#555)';
        });
        btn.addEventListener('click', (e) => { e.stopPropagation(); closeDialog(); onClick(); });
        return btn;
    };

    const closeDialog = () => {
        if (document.body.contains(overlay)) document.body.removeChild(overlay);
    };

    buttonRow.appendChild(makeButton('✗ Cancel', () => {}));
    buttonRow.appendChild(makeButton('Move presets to Root', () => onAction('move_to_root')));
    buttonRow.appendChild(makeButton('Delete all', () => onAction('cascade'), true));

    dialog.appendChild(titleEl);
    dialog.appendChild(msgEl);
    dialog.appendChild(buttonRow);
    overlay.appendChild(dialog);
    document.body.appendChild(overlay);

    overlay.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') { e.preventDefault(); closeDialog(); }
    });
    overlay.addEventListener('click', (e) => {
        if (e.target === overlay) closeDialog();
    });
}

// =========================================================================
// ContextMenu
// =========================================================================

export function showContextMenu(x, y, items) {
    document.querySelectorAll('.comfy-preset-context-menu').forEach(el => el.remove());

    const menu = document.createElement('div');
    menu.className = 'comfy-preset-context-menu';
    menu.style.cssText =
        'position:fixed;z-index:10001;min-width:150px;padding:4px;' +
        'background:var(--comfy-menu-bg,#2a2a2a);' +
        'border:1px solid var(--border-color,#555);border-radius:4px;' +
        'box-shadow:0 4px 16px rgba(0,0,0,0.6);font-family:sans-serif;';
    menu.style.left = `${Math.max(0, Math.min(x, window.innerWidth - 170))}px`;
    menu.style.top = `${Math.max(0, Math.min(y, window.innerHeight - 130))}px`;

    for (const item of items) {
        const entry = document.createElement('div');
        entry.textContent = item.label;
        entry.style.cssText =
            'height:24px;line-height:24px;padding:0 8px;border-radius:3px;cursor:pointer;' +
            'font-size:12px;color:var(--input-text,#e0e0e0);white-space:nowrap;';
        entry.addEventListener('mouseenter', () => {
            entry.style.background = '#4a90e2';
            entry.style.color = '#fff';
        });
        entry.addEventListener('mouseleave', () => {
            entry.style.background = 'transparent';
            entry.style.color = 'var(--input-text,#e0e0e0)';
        });
        entry.addEventListener('click', (e) => {
            e.stopPropagation();
            close();
            item.action();
        });
        menu.appendChild(entry);
    }

    document.body.appendChild(menu);

    function close() {
        if (document.body.contains(menu)) menu.remove();
        document.removeEventListener('mousedown', onOutside);
        document.removeEventListener('keydown', onKey);
        window.removeEventListener('blur', close);
    }

    function onOutside(e) {
        if (!menu.contains(e.target)) close();
    }

    function onKey(e) {
        if (e.key === 'Escape') close();
    }

    requestAnimationFrame(() => {
        document.addEventListener('mousedown', onOutside);
        document.addEventListener('keydown', onKey);
        window.addEventListener('blur', close);
    });
}
