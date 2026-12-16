// js/utils/group_widgets.js

// =========================================================================
// Сворачиваемые группы виджетов
// =========================================================================

// Куда «прилипают» линии от скрытых виджетов.
const HIDDEN_SLOT_Y_OFFSET = 24;

export function setupGroupHeaders(node, options) {
    const {
        groupHeaders,
        headerColors = {},
        headerDefaultColor = "#3a6ea5",
        resizeOnToggle = false,
    } = options;

    const headerSet = new Set(groupHeaders);

    // Централизованный пересчёт видимости виджетов: единая точка
    // для двух независимых механизмов — сворачивания групп и фильтра скрипта.
    node._recomputeWidgetVisibility = () => {
        for (const w of node.widgets) {
            if (!w) continue;
            if (headerSet.has(w.name)) continue;
            if (w.name === "preset_controls" || w.name === "group_toggle_panel") continue;

            // Скрытие по скрипту с учётом привязки к полю (кнопки Browse и т.п.)
            let hiddenByScript = !!w._hiddenByScript;
            if (!hiddenByScript && w._associatedField) {
                const owner = node.widgets.find(x => x.name === w._associatedField);
                hiddenByScript = !!owner?._hiddenByScript;
            }

            const shouldHide = !!w._groupHidden || hiddenByScript;
            w.hidden = shouldHide;

            // MULTILINE: не трогаем computeSize. У таких виджетов высота
            // управляется DOM-элементом или node.size (autosize off).
            // Скрытые LiteGraph сам пропускает в computeSize ноды.
            if (w.options?.multiline) continue;

            // Обычные виджеты: динамический computeSize через флаги
            /*if (!w._scriptCSInstalled) {
                w._scriptCSInstalled = true;
                const orig = w.computeSize;
                w._scriptOrigCS = orig;
                w.computeSize = function(width) {
                    // Динамическая перепроверка (учитывает _associatedField)
                    let hide = !!w._groupHidden || !!w._hiddenByScript;
                    if (!hide && w._associatedField) {
                        const owner = node.widgets.find(x => x.name === w._associatedField);
                        hide = !!owner?._hiddenByScript;
                    }
                    if (hide) return [0, -4];
                    if (typeof orig === "function") return orig.call(w, width);
                    return [width, LiteGraph.NODE_WIDGET_HEIGHT ?? 20];
                };
            }*/
        }
    };

    // Применяем/снимаем координату скрытия для одного виджета.
    // Возвращает true, если изменение прошло, false — если структура не та.
    const applyHiddenCoord = (w, hidden) => {
        try {
            if (!w || typeof w !== "object") return false;

            if (hidden) {
                // Запоминаем только если ещё не запоминали
                if (w._savedY === undefined && typeof w.y === "number") {
                    w._savedY = w.y;
                }
                if (w._savedLastY === undefined && typeof w.last_y === "number") {
                    w._savedLastY = w.last_y;
                }
                // Ставим константу только если поле уже существует
                if (typeof w.y === "number")      w.y      = HIDDEN_SLOT_Y_OFFSET;
                if (typeof w.last_y === "number") w.last_y = HIDDEN_SLOT_Y_OFFSET;
            } else {
                if (w._savedY !== undefined) {
                    w.y = w._savedY;
                    delete w._savedY;
                }
                if (w._savedLastY !== undefined) {
                    w.last_y = w._savedLastY;
                    delete w._savedLastY;
                }
            }
            return true;
        } catch (e) {
            // Ничего не делаем — просто не трогаем координаты
            return false;
        }
    };

    node.toggleGroup = (headerWidget, visible) => {
        if (headerWidget.hidden === !visible) return;

        const widgets = node.widgets;
        const headerIdx = widgets.indexOf(headerWidget);
        if (headerIdx < 0) return;

        headerWidget.hidden = !visible;

        // Граница группы — следующий заголовок из groupHeaders
        let nextHeaderIdx = widgets.length;
        for (let i = headerIdx + 1; i < widgets.length; i++) {
            if (headerSet.has(widgets[i].name)) {
                nextHeaderIdx = i;
                break;
            }
        }

        for (let i = headerIdx + 1; i < nextHeaderIdx; i++) {
            const w = widgets[i];
            w._groupHidden = !visible;   // ← было: w.hidden = !visible

            // Ищем input по имени. Если структура inputs другая — пропускаем.
            let input = null;
            try {
                if (Array.isArray(node.inputs)) {
                    input = node.inputs.find(inp => inp && inp.name === w.name) || null;
                }
            } catch (e) {
                input = null;
            }

            if (input) {
                applyHiddenCoord(w, !visible);
            }
        }
        // Пересчитываем всё разом: учитывает и group, и script
        node._recomputeWidgetVisibility?.();

        requestAnimationFrame(() => {
            try {
                if (resizeOnToggle) {
                    const newSize = node.computeSize();
                    node.setSize([node.size[0], newSize[1]]);
                }
                node.setDirtyCanvas(true, true);
            } catch (e) {
                // тихо
            }

            requestAnimationFrame(() => {
                try {
                    node.setDirtyCanvas(true, true);
                    if (node.graph) node.graph.setDirtyCanvas(true, true);
                } catch (e) {
                    // тихо
                }
            });
        });
    };

    for (const headerName of groupHeaders) {
        const widget = node.widgets.find(w => w.name === headerName);
        if (!widget) continue;

        const origCb = widget.callback;
        widget.callback = (value) => {
            node.toggleGroup(widget, !!value);
            origCb?.(value);
            if (node._groupTogglePanel?.syncState) {
                node._groupTogglePanel.syncState();
            }
        };

        widget.draw = function (ctx, _node, _widget_width, y, H) {
            const color = headerColors[widget.name] || headerDefaultColor;
            ctx.save();
            ctx.fillStyle = color;
            ctx.fillRect(6, y + 4, 3, H - 8);
            ctx.fillStyle = LiteGraph.NODE_TEXT_COLOR;
            ctx.textAlign = "left";
            ctx.textBaseline = "middle";
            ctx.fillText(widget.name, 14, y + H / 2 + 1);
            ctx.restore();
        };

        widget.hidden = false;
    }
}

function forEachTrackedWidget(node, options, fn) {
    const { groupHeaders, skipNames = [] } = options;

    const headerSet = new Set(groupHeaders);
    const skipSet = new Set([
        "preset_controls",
        "group_toggle_panel",
        ...skipNames,
    ]);

    for (const w of node.widgets) {
        if (!w || w.skipSerialize) continue;
        if (skipSet.has(w.name)) continue;
        if (headerSet.has(w.name)) continue;
        if (w.type === "button") continue;
        fn(w);
    }
}

export function recomputeDirty(node, options) {
    const baseline = node._baselineValues || {};
    let dirty = false;

    forEachTrackedWidget(node, options, (w) => {
        if (dirty) return;

        const base = Object.prototype.hasOwnProperty.call(baseline, w.name)
            ? baseline[w.name]
            : w.value;

        if (w.value !== base) {
            dirty = true;
        }
    });

    if (node._dirty !== dirty) {
        node._dirty = dirty;
        if (node._updateSaveButtonStyle) {
            node._updateSaveButtonStyle();
        }
    }

    return dirty;
}

export function attachDirtyTracking(node, options) {
    forEachTrackedWidget(node, options, (w) => {
        const origCb = w.callback;

        w.callback = function (value) {
            try {
                if (origCb) origCb.call(w, value);
            } finally {
                recomputeDirty(node, options);
            }
        };
    });
}