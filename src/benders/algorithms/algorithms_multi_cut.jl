"""
	benders_multi(planning_problem::Model, 
		subproblems::Union{Vector{Dict{Any, Any}}, DistributedArrays.DArray}, 
		linking_variables_sub::Dict, 
		setup::Dict,
		period_to_subproblem_map::Dict{Int,Vector{Int}}
	)

Implements a regularized multi-cut Benders decomposition algorithm for solving large-scale energy systems planning problems.

## Regularized Multi-cut Algorithm from:
F. Pecci and J. D. Jenkins (2025). “Regularized Benders Decomposition for High Performance Capacity Expansion Models”. doi: [10.1109/TPWRS.2025.3526413](https://ieeexplore.ieee.org/document/10829583)

It's a regularized version of the Benders decomposition algorithm in:

A. Jacobson, F. Pecci, N. Sepulveda, Q. Xu, and J. Jenkins (2024). “A computationally efficient Benders decomposition for energy systems planning problems with detailed operations and time-coupling constraints.” doi: [https://doi.org/10.1287/ijoo.2023.0005](https://doi.org/10.1287/ijoo.2023.0005)

# Arguments
- `planning_problem::Model`: The upper-level problem JuMP model representing the planning decisions (e.g., investment decisions, policy budgeting variables, multi-day storage states).
- `subproblems::Union{Vector{Dict{Any, Any}},DistributedArrays.DArray}`: Collection of lower-level subproblems (i.e., the operational problems for each sub-period)
- `linking_variables_sub::Dict`: Mapping between subproblems and their associated linking variables
- `setup::Dict`: Algorithm parameters including:
	- `MaxIter`: Maximum number of iterations
	- `ConvTol`: Convergence tolerance
	- `MaxCpuTime`: Maximum CPU time allowed
	- `StabParam`: Stabilization parameter γ
	- `StabDynamic`: Boolean for dynamic stabilization adjustment
	- `IntegerInvestment`: Boolean for integer investment variables
- `reformat_logging::Bool = false`: MacroEnergySolvers will reformat logging output if set to true

# Returns
@NamedTuple containing:
- `planning_problem`: Updated upper-level problem model
- `planning_sol`: Best planning solution found
- `subop_sol`: Subproblem solutions corresponding to the best planning solution
- `LB_hist`: History of lower bounds
- `UB_hist`: History of upper bounds
- `cpu_time`: CPU time history
- `planning_sol_hist`: Solution history for linking variables
"""
function benders_multi(planning_problem::Model,subproblems::Union{Vector{Dict{Any, Any}},DistributedArrays.DArray},linking_variables_sub::Dict,setup::Dict,period_to_subproblem_map::Dict{Int,Vector{Int}},reformat_logging::Bool=false; case_path::Union{Nothing,String}=nothing, v::Bool=false)
	
	# Initialize the MacroEnergySolvers logger
	if reformat_logging
		old_logger = set_logger(Logging.Info)
		LOGS_REFORMATTED = true
	else
		LOGS_REFORMATTED = false
	end
	@info("Running Benders decomposition algorithm from `MacroEnergySolvers.jl`")
	
	expect_feasible_subproblems = setup[:ExpectFeasibleSubproblems];

	if expect_feasible_subproblems == true
		@info("Feasibility cuts will not be computed because ExpectFeasibleSubproblems is set to true.")
	else
		add_slacks_to_subproblems!(subproblems);
	end

	## Start solver time
	solver_start_time = time()

	# Benders log for output
	benders_log = DataFrame(
	k = Int[],
	LB = Float64[],
	UB = Float64[],
	Gap = Float64[],
	CPU_Time_sec = Float64[],
	Solve_Subproblem_Time_sec = Float64[],
	Update_Planning_Time_sec = Float64[],
	Solve_Planning_Time_sec = Float64[],
	Solve_First_Integer_Planning_Time_sec = Float64[],
	Solve_Interior_Time_sec = Float64[],
	MP_Is_MILP = Int[],
	VI_Deleted = Int[])

	commit_row!(row::Dict{Symbol,Any}) = push!(benders_log, (; row...))

    #### Algorithm parameters:
	MaxIter = setup[:MaxIter];
    ConvTol = setup[:ConvTol];
	MaxCpuTime = setup[:MaxCpuTime];
	γ = setup[:StabParam];
	
	stab_dynamic = setup[:StabDynamic];

	if γ ≈ 0.0
		stab_method = "off";
	else
		stab_method = "int_level_set";
	end

    integer_investment = setup[:IntegerInvestment];

	integer_routine_flag = false
	planning_variables_ref = all_variables(planning_problem);
	planning_variables = name.(planning_variables_ref);

	if integer_investment == 1 && stab_method != "off"
		integer_variables = planning_variables_ref[is_integer.(planning_variables_ref)];
		binary_variables = planning_variables_ref[is_binary.(planning_variables_ref)];
		unset_integer.(integer_variables)
		unset_binary.(binary_variables)
		integer_routine_flag = true;
	end

    #### Initialize UB and LB
	planning_sol, LB = solve_planning_problem(planning_problem,planning_variables);

    UB = Inf;

    LB_hist = Float64[];
    UB_hist = Float64[];
    cpu_time = Float64[];

	planning_sol_best = deepcopy(planning_sol);
	subop_sol_best = Dict{Any,Any}()

	planning_sol_hist = [planning_sol.values[s] for s in planning_variables];

	historical_subop_runtime = Dict{Int, Dict{Int, NamedTuple}}()

	linking_vars_ref = Dict{Int, Vector{Tuple{VariableRef,String}}}()

	for (w, names) in linking_variables_sub
		linking_vars_ref[w] = [(variable_by_name(planning_problem, name), name) for name in names]
	end

    #### Run Benders iterations
    for k = 0:MaxIter
		#For Benders log
		cpu_first_integer_planning_sol = 0.0
		cpu_stab_method = 0.0
		mp_is_milp = (integer_investment == 1 && integer_routine_flag == false) ? 1 : 0
		vi_deleted = 0

		############################ Part 2: Solve SP ############################
		planning_sol_hist = hcat(planning_sol_hist, [planning_sol.values[s] for s in planning_variables])
		start_subop_sol = time();
		subop_sol = solve_subproblems(subproblems,planning_sol,expect_feasible_subproblems);
		cpu_subop_sol = time()-start_subop_sol;
		@info("Solving the subproblems required $(tidy_timing(cpu_subop_sol)) seconds")

		############################ Part 2.1: Logging subproblem stats ############################

        # Initialize container for subproblem runtimes in iteration k
        historical_subop_runtime[k] = Dict{Int, NamedTuple}()

        for w in keys(subop_sol)
            historical_subop_runtime[k][w] = (
                runtime = subop_sol[w].cpu_subop_run,
            )
        end

		############################ Part 3: Compute UB ############################
		
		UBnew = compute_upper_bound_multi_cuts(planning_problem,planning_sol,subop_sol);
			
		@info("Computed UB: $UBnew")

		if UBnew < UB
			planning_sol_best = deepcopy(planning_sol);
			subop_sol_best = deepcopy(subop_sol);
			UB = UBnew;
		end

		############################ Part 4: Update Planning Problem ############################
		@info("Updating the planning problem....")
		time_start_update = time()
		update_planning_problem_multi_cuts!(planning_problem,subop_sol,planning_sol,linking_variables_sub)
		time_planning_update = time()-time_start_update
		@info("Done updating the planning problem. It took $(tidy_timing(time_planning_update)) seconds).")

		############################ Part 4.1: Delete Valid Inequality Constraints ############################
		if haskey(planning_problem.ext, :VI)
			disable_after = planning_problem.ext[:VI][:disable_after]
			if disable_after > 0 && k == disable_after
				@info "Deleting Benders valid inequality constraints after warm start of $disable_after iterations"
				for con in planning_problem.ext[:VI][:cons]
					JuMP.delete(planning_problem, con)
				end
				delete!(planning_problem.ext, :VI)
				vi_deleted = 1
			end
		end		

		############################ Part 5: Solve Planning Problem ############################
		start_planning_sol = time()
		unst_planning_sol, LBnew = solve_planning_problem(planning_problem,planning_variables);
		cpu_planning_sol = time()-start_planning_sol;
		@info("Solving the planning problem required $(tidy_timing(cpu_planning_sol)) seconds")

		LB = max(LB,LBnew);
		@info("The optimal value of the planning problem is $LBnew")

		############################ Part 6: Update Benders Log ############################
		append!(LB_hist,LB)
        append!(UB_hist,UB)
        append!(cpu_time,time()-solver_start_time)

		running_gap = (UB-LB)/abs(LB)

		info_string = "k = $k      LB = $(round_from_tol(LB, ConvTol, 2))     UB = $(round_from_tol(UB, ConvTol, 2))       Gap = $(round_from_tol(running_gap, ConvTol, 2))       CPU Time = $(tidy_timing(cpu_time[end]))"
		
		if any(subop_sol[w].theta_coeff==0 for w in keys(subop_sol))
			@info("*** $info_string")
		else
			@info("$info_string")
		end

		# Update Benders log
		row = Dict{Symbol,Any}(
			:k => k,
			:LB => LB,
			:UB => UB,
			:Gap => running_gap,
			:CPU_Time_sec => cpu_time[end],
			:Solve_Subproblem_Time_sec => cpu_subop_sol,
			:Update_Planning_Time_sec => time_planning_update,
			:Solve_Planning_Time_sec => cpu_planning_sol,
			:Solve_First_Integer_Planning_Time_sec => cpu_first_integer_planning_sol,
			:Solve_Interior_Time_sec => cpu_stab_method,
			:MP_Is_MILP => mp_is_milp,
			:VI_Deleted => vi_deleted
		)

		#write_lambda_csv!(case_path, k, subop_sol, linking_variables_sub)

		############################ Part 7: Convergence Check and Interior Problem ############################
        if running_gap <= ConvTol
			if integer_routine_flag
				@info("*** Switching on integer constraints *** ")
				UB = Inf;
				set_integer.(integer_variables)
				set_binary.(binary_variables)

				start_first_integer_planning_sol = time()

				planning_sol, LB = solve_planning_problem(planning_problem,planning_variables);

				cpu_first_integer_planning_sol = time()-start_first_integer_planning_sol;

				planning_sol_best = deepcopy(planning_sol);
				integer_routine_flag = false;

				row[:Solve_First_Integer_Planning_Time_sec] = cpu_first_integer_planning_sol
			
			else
				commit_row!(row)
				break
			end
		elseif (cpu_time[end] >= MaxCpuTime)|| (k == MaxIter)
			break
		elseif UB==Inf
			planning_sol = deepcopy(unst_planning_sol);
		else
			if stab_method == "int_level_set"
				if stab_dynamic == true && k >= 1
					γ = update_stab_param(γ,UB_hist[end],LB_hist[end],UB_hist[end-1],LB_hist[end-1]);
				end

				start_stab_method = time()
				if  integer_investment==1 && integer_routine_flag==false
					unset_integer.(integer_variables)
					unset_binary.(binary_variables)
					for v in integer_variables
						fix(v,unst_planning_sol.values[name(v)];force=true)
					end
					for v in binary_variables
						fix(v,unst_planning_sol.values[name(v)];force=true)
					end
                    @info("Solving the interior level set problem with γ = $γ")
					planning_sol = solve_int_level_set_problem(planning_problem,planning_variables,unst_planning_sol,LB,UB,γ);
					unfix.(integer_variables)
					unfix.(binary_variables)
					set_integer.(integer_variables)
					set_binary.(binary_variables)
					set_lower_bound.(integer_variables,0.0)
					set_lower_bound.(binary_variables,0.0)
				else
                    @info("Solving the interior level set problem with γ = $γ")
					planning_sol = solve_int_level_set_problem(planning_problem,planning_variables,unst_planning_sol,LB,UB,γ);
				end
				cpu_stab_method = time()-start_stab_method;
				row[:Solve_Interior_Time_sec] = cpu_stab_method
				@info("Solving the interior level set problem required $(tidy_timing(cpu_stab_method)) seconds")
			else
				planning_sol = deepcopy(unst_planning_sol);
			end
		end

		commit_row!(row)
    end

	############################ Part 8: Write Logs ############################

	if reformat_logging && LOGS_REFORMATTED
		# Restore the old logger
		set_logger(old_logger)
	end

	# Write Benders log
	if case_path !== nothing
		csv_path = joinpath(case_path, "benders_log.csv")
		CSV.write(csv_path, benders_log)
		@info("Benders iteration log written to $csv_path")
	end

	# Write subproblem runtime log
	if case_path !== nothing && !isempty(historical_subop_runtime)

		iters = sort(collect(keys(historical_subop_runtime)))
		all_ws = sort(
			unique(vcat([collect(keys(historical_subop_runtime[k])) for k in iters]...))
		)

		rows = map(iters) do k
			pairs = (
				Iteration = k,
				(Symbol("Subproblem_$(w)") => get(historical_subop_runtime[k], w, (runtime = missing,)).runtime
				for w in all_ws)...
			)
			pairs
		end

		runtime_df = DataFrame(rows)

		runtime_csv_path = joinpath(case_path, "benders_subproblem_runtimes.csv")
		CSV.write(runtime_csv_path, runtime_df)

		@info "Subproblem runtimes written to $runtime_csv_path"
	end

	return (planning_problem=planning_problem,planning_sol = planning_sol_best, subop_sol = subop_sol_best,LB_hist = LB_hist,UB_hist = UB_hist,cpu_time = cpu_time, planning_sol_hist = planning_sol_hist, final_group_map = nothing)
end
