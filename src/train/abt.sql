SELECT
    DATE(s.datetime) AS date
    ,s.datetime
    
    ,c.candle_order
    ,c.bullish_candle
    ,c.bearish_candle
    ,c.doji_candle
    ,c.inside_candle
    ,c.outside_candle
    ,c.reverse_candle
    ,c.trend_candle
    ,c.tick_volume
    ,c.candle_size
    ,c.candle_body_size
    ,c.candle_body_percentage
    ,c.directional_force_percentage
    
    ,b.total_bullish
    ,b.total_bullish_last_3_candles
    ,b.total_bullish_last_5_candles
    ,b.total_bullish_last_10_candles
    ,b.total_bearish
    ,b.total_bearish_last_3_candles
    ,b.total_bearish_last_5_candles
    ,b.total_bearish_last_10_candles
    ,b.total_doji
    ,b.total_doji_last_3_candles
    ,b.total_doji_last_5_candles
    ,b.total_doji_last_10_candles
    ,b.total_inside
    ,b.total_inside_last_3_candles
    ,b.total_inside_last_5_candles
    ,b.total_inside_last_10_candles
    ,b.total_outside
    ,b.total_outside_last_3_candles
    ,b.total_outside_last_5_candles
    ,b.total_outside_last_10_candles
    ,b.total_reverse
    ,b.total_reverse_last_3_candles
    ,b.total_reverse_last_5_candles
    ,b.total_reverse_last_10_candles
    ,b.total_trend
    ,b.total_trend_last_3_candles
    ,b.total_trend_last_5_candles
    ,b.total_trend_last_10_candles
    ,b.candle_body_size_balance

    ,CASE
        WHEN LEAD(s.close, {n_next_target}) OVER (ORDER BY s.datetime) > s.close THEN 1
        ELSE 0
    END AS flHighCloseNext{n_next_target}


FROM {symbol}_{freq}_silver AS s
INNER JOIN {symbol}_{freq}_fs_current_candle AS c
    ON c.datetime = s.datetime
INNER JOIN {symbol}_{freq}_fs_balance_candles AS b
    ON b.datetime = s.datetime


