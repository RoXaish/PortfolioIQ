"""Core return, risk, and drawdown metrics for PortfolioIQ.

Planned for Phase 02+:
- Simple daily returns from consecutive valid observations (no silent forward-filling).
- Cumulative returns and CAGR using actual elapsed calendar time.
- Annualised volatility and Sharpe ratio using 252 trading periods per year and
  geometrically equivalent daily risk-free rates.
- Maximum drawdown and underwater drawdown series.
- Covariance and correlation matrices with explicit edge-case handling.
"""
