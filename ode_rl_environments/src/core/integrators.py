"""
Simple integration methods wrapper.

Provides different integration methods in a clean, simple interface.
"""

import numpy as np
from scipy.integrate import solve_ivp


def integrate_step(method: str, ode_func, state: np.ndarray, time: float, dt: float) -> np.ndarray:
    """
    Perform one integration step using the specified method.
    
    Args:
        method: Integration method name
        ode_func: Function that computes dX/dt = f(X, t) 
        state: Current state vector
        time: Current time
        dt: Time step
        
    Returns:
        New state after one integration step
    """
    
    if method == 'EULER':
        # Basic forward Euler: X_new = X + dt * f(X, t)
        derivatives = ode_func(state, time)
        return state + dt * derivatives
        
    elif method == 'EULER_IMPROVED':
        # Heun's method (improved Euler): better accuracy, 2x cost
        k1 = ode_func(state, time)
        k2 = ode_func(state + dt * k1, time + dt)
        return state + 0.5 * dt * (k1 + k2)
        
    elif method == 'EULER_MIDPOINT':
        # Midpoint method: good accuracy/cost balance
        k1 = ode_func(state, time)
        k2 = ode_func(state + 0.5 * dt * k1, time + 0.5 * dt)
        return state + dt * k2
        
    elif method == 'RK4':
        # Classic 4th-order Runge-Kutta
        k1 = ode_func(state, time)
        k2 = ode_func(state + 0.5 * dt * k1, time + 0.5 * dt)
        k3 = ode_func(state + 0.5 * dt * k2, time + 0.5 * dt)  
        k4 = ode_func(state + dt * k3, time + dt)
        return state + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
        
    else:
        # Adaptive methods using scipy
        solution = solve_ivp(
            fun=lambda t, X: ode_func(X, t),
            t_span=(time, time + dt),
            y0=state,
            method=method
        )
        return solution.y[:, -1]


def get_method_info(method: str) -> dict:
    """Get information about a specific integration method."""
    
    method_info = {
        'EULER': {
            'name': 'Forward Euler',
            'order': 1,
            'cost': 1,
            'adaptive': False,
            'description': 'Basic explicit method, fastest but least accurate'
        },
        'EULER_IMPROVED': {
            'name': 'Improved Euler (Heun)',
            'order': 2, 
            'cost': 2,
            'adaptive': False,
            'description': 'Better accuracy than basic Euler, predictable cost'
        },
        'EULER_MIDPOINT': {
            'name': 'Midpoint Euler',
            'order': 2,
            'cost': 2,
            'adaptive': False,
            'description': 'Good accuracy/cost balance, still predictable'
        },
        'RK4': {
            'name': 'Runge-Kutta 4th Order',
            'order': 4,
            'cost': 4,
            'adaptive': False,
            'description': 'Classic high-accuracy fixed-step method'
        },
        'RK45': {
            'name': 'Runge-Kutta 4(5) Adaptive',
            'order': 5,
            'cost': 'variable',
            'adaptive': True,
            'description': 'Scipy adaptive method with automatic error control'
        },
        'RK23': {
            'name': 'Runge-Kutta 2(3) Adaptive', 
            'order': 3,
            'cost': 'variable',
            'adaptive': True,
            'description': 'Scipy adaptive method, faster than RK45'
        },
        'LSODA': {
            'name': 'LSODA Adaptive',
            'order': 12,
            'cost': 'variable', 
            'adaptive': True,
            'description': 'Scipy adaptive method, switches between stiff/non-stiff'
        },
        'Radau': {
            'name': 'Radau Implicit',
            'order': 5,
            'cost': 'variable',
            'adaptive': True,
            'description': 'Scipy implicit method for stiff systems'
        },
        'BDF': {
            'name': 'Backward Differentiation Formula',
            'order': 5, 
            'cost': 'variable',
            'adaptive': True,
            'description': 'Scipy implicit method for stiff systems'
        }
    }
    
    return method_info.get(method, {
        'name': method,
        'order': 'unknown',
        'cost': 'unknown', 
        'adaptive': True,
        'description': 'Unknown method'
    })


def list_available_methods() -> list:
    """List all available integration methods."""
    return [
        'EULER',
        'EULER_IMPROVED', 
        'EULER_MIDPOINT',
        'RK4',
        'RK45',
        'RK23',
        'LSODA',
        'Radau',
        'BDF'
    ]


def get_fixed_step_methods() -> list:
    """Get list of fixed-step methods (predictable performance)."""
    return ['EULER', 'EULER_IMPROVED', 'EULER_MIDPOINT', 'RK4']


def get_adaptive_methods() -> list:
    """Get list of adaptive methods (variable performance).""" 
    return ['RK45', 'RK23', 'LSODA', 'Radau', 'BDF']