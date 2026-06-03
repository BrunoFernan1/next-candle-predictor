WITH tab_balance AS (

    SELECT
        *
        ,CASE 
            WHEN bearish_candle = 1 THEN candle_body_size * -1.0
            ELSE candle_body_size
        END AS candle_body_size_balance

    FROM {symbol}_{freq}_silver

    WHERE DATE(datetime) = '{date}'

)


SELECT
    datetime
    ,SUM(bullish_candle) OVER (ORDER BY datetime) AS total_bullish
    ,SUM(bullish_candle) OVER (
        ORDER BY datetime
        ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
    ) AS total_bullish_last_3_candles
    ,SUM(bullish_candle) OVER (
        ORDER BY datetime
        ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
    ) AS total_bullish_last_5_candles
    ,SUM(bullish_candle) OVER (
        ORDER BY datetime
        ROWS BETWEEN 9 PRECEDING AND CURRENT ROW
    ) AS total_bullish_last_10_candles
    
    ,SUM(bearish_candle) OVER (ORDER BY datetime) AS total_bearish
    ,SUM(bearish_candle) OVER (
        ORDER BY datetime
        ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
    ) AS total_bearish_last_3_candles
    ,SUM(bearish_candle) OVER (
        ORDER BY datetime
        ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
    ) AS total_bearish_last_5_candles
    ,SUM(bearish_candle) OVER (
        ORDER BY datetime
        ROWS BETWEEN 9 PRECEDING AND CURRENT ROW
    ) AS total_bearish_last_10_candles
    
    ,SUM(doji_candle) OVER (ORDER BY datetime) AS total_doji
    ,SUM(doji_candle) OVER (
        ORDER BY datetime
        ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
    ) AS total_doji_last_3_candles
    ,SUM(doji_candle) OVER (
        ORDER BY datetime
        ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
    ) AS total_doji_last_5_candles
    ,SUM(doji_candle) OVER (
        ORDER BY datetime
        ROWS BETWEEN 9 PRECEDING AND CURRENT ROW
    ) AS total_doji_last_10_candles
    
    ,SUM(inside_candle) OVER (ORDER BY datetime) AS total_inside
    ,SUM(inside_candle) OVER (
        ORDER BY datetime
        ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
    ) AS total_inside_last_3_candles
    ,SUM(inside_candle) OVER (
        ORDER BY datetime
        ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
    ) AS total_inside_last_5_candles
    ,SUM(inside_candle) OVER (
        ORDER BY datetime
        ROWS BETWEEN 9 PRECEDING AND CURRENT ROW
    ) AS total_inside_last_10_candles

    ,SUM(outside_candle) OVER (ORDER BY datetime) AS total_outside
    ,SUM(outside_candle) OVER (
        ORDER BY datetime
        ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
    ) AS total_outside_last_3_candles
    ,SUM(outside_candle) OVER (
        ORDER BY datetime
        ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
    ) AS total_outside_last_5_candles
    ,SUM(outside_candle) OVER (
        ORDER BY datetime
        ROWS BETWEEN 9 PRECEDING AND CURRENT ROW
    ) AS total_outside_last_10_candles
    
    ,SUM(reverse_candle) OVER (ORDER BY datetime) AS total_reverse
    ,SUM(reverse_candle) OVER (
        ORDER BY datetime
        ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
    ) AS total_reverse_last_3_candles
    ,SUM(reverse_candle) OVER (
        ORDER BY datetime
        ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
    ) AS total_reverse_last_5_candles
    ,SUM(reverse_candle) OVER (
        ORDER BY datetime
        ROWS BETWEEN 9 PRECEDING AND CURRENT ROW
    ) AS total_reverse_last_10_candles
    
    ,SUM(trend_candle) OVER (ORDER BY datetime) AS total_trend
    ,SUM(trend_candle) OVER (
        ORDER BY datetime
        ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
    ) AS total_trend_last_3_candles
    ,SUM(trend_candle) OVER (
        ORDER BY datetime
        ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
    ) AS total_trend_last_5_candles
    ,SUM(trend_candle) OVER (
        ORDER BY datetime
        ROWS BETWEEN 9 PRECEDING AND CURRENT ROW
    ) AS total_trend_last_10_candles
    
    ,SUM(candle_body_size_balance) OVER (ORDER BY datetime) AS candle_body_size_balance

FROM tab_balance

