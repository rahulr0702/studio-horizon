import { useCallback, useReducer } from "react";

const LIMIT = 100;

/** Pure undo/redo state machine (exported for tests). */
export function historyReducer(state, action) {
  switch (action.type) {
    case "set": {
      const value = typeof action.value === "function" ? action.value(state.present) : action.value;
      if (value === state.present) return state;
      return { past: [...state.past, state.present].slice(-LIMIT), present: value, future: [] };
    }
    case "undo":
      if (!state.past.length) return state;
      return { past: state.past.slice(0, -1), present: state.past[state.past.length - 1], future: [state.present, ...state.future] };
    case "redo":
      if (!state.future.length) return state;
      return { past: [...state.past, state.present], present: state.future[0], future: state.future.slice(1) };
    case "reset":
      return { past: [], present: action.value, future: [] };
    default:
      return state;
  }
}

export function useHistory(initial) {
  const [state, dispatch] = useReducer(historyReducer, { past: [], present: initial, future: [] });
  return {
    value: state.present,
    set: useCallback((value) => dispatch({ type: "set", value }), []),
    undo: useCallback(() => dispatch({ type: "undo" }), []),
    redo: useCallback(() => dispatch({ type: "redo" }), []),
    reset: useCallback((value) => dispatch({ type: "reset", value }), []),
    canUndo: state.past.length > 0,
    canRedo: state.future.length > 0,
  };
}
