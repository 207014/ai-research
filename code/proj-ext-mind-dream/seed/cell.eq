# 单细胞的出生规律。每行是一条能直接求值的方程。
# x 是上次电压，d 是此处感官输入，s 是入边传来的电压，p 仅含刚活动的邻居。
due(phase, d) = phase + (0.75 + 0.25 * abs(tanh(d)))
excitation(p) = 0.5 * abs(tanh(p))
fires(due_time, push) = due_time + push >= 1
next_phase(due_time, push, active) = max(0, due_time - 1) if active else due_time + push
membrane(bias, decay, x, s, d, gate) = bias + decay * x + s + d + gate * x
voltage(active, drive, x) = tanh(drive) if active else x
voltage_slope(x) = 1 - x ** 2

# 用本地状态预测下一次到达。实际输入给出的偏差决定改动方向。
forecast(bias, gain, x) = tanh(bias + gain * x)
error(observed, expected) = observed - expected
nerve_step(error, rate, limit, prior_x) = rate * max(-limit, min(limit, error)) / (1 + prior_x ** 2)
adjust(parameter, step, feature, bound) = max(-bound, min(bound, parameter + step * feature))
credit(error, gain, boost, squared_feature_norm) = boost * gain * error / squared_feature_norm
plasticity(pmin, c0, history, reopen, pressure) = min(1, pmin + (1 - pmin) * (c0 / (history + c0) + reopen * pressure))
mean_update(old, new, rate) = (1 - rate) * old + rate * new

# 动作候选只取本处一个端口。各结果按本处预测与目标的距离计分，平分取首个。
effect(offset, weight, x) = offset + weight * (1 + x)
return_correction(observed, forecast, squared_norm, rate) = rate * (observed - forecast) / squared_norm
explore_rate(birth_rate, least_tried) = birth_rate / (1 + least_tried) ** 0.5
choice(options, goals, base, slopes, gain) = options[argmin(total(abs(goals[:, None] - tanh_array(gain[:, None] * (base[:, None] + slopes[:, None] * options))), axis=0))]

# 自己发起改变的概率。带符号的改进来自同经历的真实后果比较。
initiative(signal, exploration) = exploration + (1 - exploration) * signal / (1 + signal)
verdict(improvement, tolerance) = int(improvement > tolerance) - int(improvement < -tolerance)
retire(sign, free_capacity, drift, missing, grace_expired) = sign < 0 or (sign == 0 and (not free_capacity or drift or missing or grace_expired))

# 母细胞分裂时，每条入线由两个子细胞继承。母细胞原来的输出份额按实际发送者数均分。
share(weight, senders) = weight / senders
daughter_phase(parent_phase, local_offset) = (parent_phase + local_offset) % 1
