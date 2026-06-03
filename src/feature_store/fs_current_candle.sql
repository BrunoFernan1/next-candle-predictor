SELECT
    datetime
    ,ROW_NUMBER() OVER (
        PARTITION BY DATE(datetime) 
        ORDER BY datetime
    ) as candle_order
    ,bullish_candle
    ,bearish_candle
    ,doji_candle
    ,inside_candle
    ,outside_candle
    ,reverse_candle
    ,trend_candle
    ,tick_volume
    ,candle_size
    ,candle_body_size
    ,candle_body_percentage
    ,directional_force_percentage

FROM {symbol}_{freq}_silver

WHERE DATE(datetime) = '{date}'