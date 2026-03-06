/**
 * Virtual Pointer — In-page cursor controlled by hand gestures.
 *
 * Reads pointer state from a hidden JSON component (#pointer-state textarea)
 * and renders a floating cursor on the Gradio page. Dispatches click events
 * on PINCH_TAP gesture.
 */

(function () {
    "use strict";

    /* ── Create cursor element ─────────────────────────────── */
    const cursor = document.createElement("div");
    cursor.id = "vptr-cursor";
    Object.assign(cursor.style, {
        position: "fixed",
        top: "0px",
        left: "0px",
        width: "24px",
        height: "24px",
        borderRadius: "50%",
        background: "radial-gradient(circle, rgba(233,69,96,1) 0%, rgba(233,69,96,0.3) 70%, transparent 100%)",
        border: "2px solid rgba(255,255,255,0.8)",
        boxShadow: "0 0 18px rgba(233,69,96,0.7), 0 0 6px rgba(255,255,255,0.4)",
        pointerEvents: "none",
        zIndex: "99999",
        transform: "translate(-50%, -50%)",
        transition: "left 0.06s linear, top 0.06s linear, box-shadow 0.15s ease",
        display: "none",
    });
    document.body.appendChild(cursor);

    /* ── Click ripple element ──────────────────────────────── */
    const ripple = document.createElement("div");
    ripple.id = "vptr-ripple";
    Object.assign(ripple.style, {
        position: "fixed",
        width: "40px",
        height: "40px",
        borderRadius: "50%",
        border: "2px solid #e94560",
        pointerEvents: "none",
        zIndex: "99998",
        transform: "translate(-50%, -50%) scale(0)",
        opacity: "0",
    });
    document.body.appendChild(ripple);

    /* ── State ─────────────────────────────────────────────── */
    let lastAction = "idle";
    let clickCooldown = false;
    let visible = false;

    /* ── Ripple animation ──────────────────────────────────── */
    function showRipple(x, y) {
        ripple.style.left = x + "px";
        ripple.style.top = y + "px";
        ripple.style.opacity = "1";
        ripple.style.transform = "translate(-50%, -50%) scale(0)";
        // Trigger reflow
        void ripple.offsetWidth;
        ripple.style.transition = "transform 0.35s ease-out, opacity 0.35s ease-out";
        ripple.style.transform = "translate(-50%, -50%) scale(2.5)";
        ripple.style.opacity = "0";
        setTimeout(function () {
            ripple.style.transition = "none";
        }, 400);
    }

    /* ── Click dispatch ────────────────────────────────────── */
    function dispatchClick(x, y) {
        if (clickCooldown) return;
        clickCooldown = true;
        setTimeout(function () { clickCooldown = false; }, 500);

        showRipple(x, y);

        // Flash cursor
        cursor.style.boxShadow = "0 0 30px rgba(255,255,255,0.9), 0 0 12px rgba(233,69,96,1)";
        setTimeout(function () {
            cursor.style.boxShadow = "0 0 18px rgba(233,69,96,0.7), 0 0 6px rgba(255,255,255,0.4)";
        }, 200);

        // Find and click element under cursor
        var el = document.elementFromPoint(x, y);
        if (el) {
            // Try to find the closest clickable ancestor
            var clickable = el.closest("button, a, [role='button'], input[type='submit'], .gradio-button");
            if (clickable) {
                clickable.click();
                console.log("[VPtr] Clicked:", clickable.tagName, clickable.textContent?.slice(0, 30));
            } else {
                // Fallback: click the element itself
                el.click();
                console.log("[VPtr] Clicked (fallback):", el.tagName);
            }
        }
    }

    /* ── Drag visual ───────────────────────────────────────── */
    function setDragMode(active) {
        if (active) {
            cursor.style.background = "radial-gradient(circle, rgba(252,196,25,1) 0%, rgba(252,196,25,0.3) 70%, transparent 100%)";
            cursor.style.borderColor = "rgba(252,196,25,0.9)";
            cursor.style.boxShadow = "0 0 18px rgba(252,196,25,0.7), 0 0 6px rgba(255,255,255,0.4)";
        } else {
            cursor.style.background = "radial-gradient(circle, rgba(233,69,96,1) 0%, rgba(233,69,96,0.3) 70%, transparent 100%)";
            cursor.style.borderColor = "rgba(255,255,255,0.8)";
            cursor.style.boxShadow = "0 0 18px rgba(233,69,96,0.7), 0 0 6px rgba(255,255,255,0.4)";
        }
    }

    /* ── Poll the hidden JSON element for pointer state ────── */
    function readPointerState() {
        var container = document.querySelector("#pointer-state");
        if (!container) return null;
        var textarea = container.querySelector("textarea");
        if (!textarea) return null;
        var raw = textarea.value;
        if (!raw || raw === "null") return null;
        try {
            return JSON.parse(raw);
        } catch (e) {
            return null;
        }
    }

    function update() {
        var state = readPointerState();
        if (!state || typeof state.x !== "number") {
            if (visible) {
                cursor.style.display = "none";
                visible = false;
            }
            requestAnimationFrame(update);
            return;
        }

        // Show cursor
        if (!visible) {
            cursor.style.display = "block";
            visible = true;
        }

        // Map normalised coords to viewport
        var vw = window.innerWidth;
        var vh = window.innerHeight;
        var px = state.x * vw;
        var py = state.y * vh;

        // Clamp
        px = Math.max(0, Math.min(vw, px));
        py = Math.max(0, Math.min(vh, py));

        cursor.style.left = px + "px";
        cursor.style.top = py + "px";

        // Handle actions
        var action = state.action || "idle";

        if (action === "click" && lastAction !== "click") {
            dispatchClick(px, py);
        }

        setDragMode(action === "drag");

        lastAction = action;

        requestAnimationFrame(update);
    }

    // Start polling after page loads
    if (document.readyState === "complete") {
        requestAnimationFrame(update);
    } else {
        window.addEventListener("load", function () {
            requestAnimationFrame(update);
        });
    }

    console.log("[VPtr] Virtual Pointer initialised");
})();
