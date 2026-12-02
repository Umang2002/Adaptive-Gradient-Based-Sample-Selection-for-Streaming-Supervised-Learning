def stream_train(model, data_stream, optimizer, criterion, device,
                 scorer, accept_fn, eval_runner,
                 extract_grad=None, pre_step_fn=None, on_accept=None):
    model.train()
    for step, (x, y, is_mis, idx) in enumerate(data_stream):
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        out  = model(x)
        loss = criterion(out, y)
        loss.backward()

        gi    = extract_grad(model) if extract_grad is not None else None
        score = scorer(gi, out.detach(), y, loss.detach().item(), step)
        accept = accept_fn(score, step)

        if accept:
            if pre_step_fn is not None:
                pre_step_fn(model)      # e.g. capture w_before for Δw tracking
            optimizer.step()
            if on_accept is not None:
                on_accept(gi)

        eval_runner.log_step(step, score, accept, is_mis)
        if eval_runner.should_eval(step):
            eval_runner.eval_test(model, step)
