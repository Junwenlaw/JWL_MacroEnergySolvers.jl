"""
	benders_multi_partial_SP(planning_problem::Model, 
		subproblems::Union{Vector{Dict{Any, Any}}, DistributedArrays.DArray}, 
		linking_variables_sub::Dict, 
		setup::Dict,
		period_to_subproblem_map::Dict{Int,Vector{Int}}
	)

This algorithm allows the solving of partial SP sets based on representative medoid of an adaptive partition map obtained from 
clustering subproblem (SP) results (e.g. obj val, lambdas, and dispatch time series) at regular iteration intervals.

	- The user can also enforce to solve all SP at specified intervals in between clustering events
	- All SP will be solved during clustering iterations due to the requirment of clustering over all SP results
	- The user can also set a warm-start to specify the number of initial iterations to solve all SP
	- UB of partial SP solves iterations will be kept the same as the UB of the latest full SP solve iteration
	- Certification of convergence will only take place on interations where all SP are solved
	- For regularized Benders algorithm in integer models, all SP will be solved for iterations after integer variables are turned on
	- The grouped Benders cuts will contain a mix of 

For example, if adaptive clustering takes place every 8 iterations to cluster 52 SP into 16 groups, a warm-start of 4 iterations is selected, and enforcing full solve SP every 2 iterations
	- k = 1:4, all 52 SP solved: warm-start
	- k = 5, only the 16 SP representing the medoids of the partition map are solved
	- k = 6, all 52 SP solved: enforcing full SP solve every 2 iterations
	- k = 7, only the 16 SP representing the medoids of the partition map are solved
	- k = 8, all 52 SP solved: clustering iteration

J. W. Law (2026)

## Algorithm implemented by extending benchmark MacroEnergySolvers regularized multi-cut formulation based on:
F. Pecci and J. D. Jenkins (2025). “Regularized Benders Decomposition for High Performance Capacity Expansion Models”. doi: [10.1109/TPWRS.2025.3526413](https://ieeexplore.ieee.org/document/10829583)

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
function benders_multi_partial_SP(planning_problem::Model,subproblems::Union{Vector{Dict{Any, Any}},DistributedArrays.DArray},linking_variables_sub::Dict,setup::Dict,period_to_subproblem_map::Dict{Int,Vector{Int}},reformat_logging::Bool=false; get_flow_func = nothing, reshape_wide_func = nothing, case_path::Union{Nothing,String}=nothing, v::Bool=false)
	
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
	Adaptive_Clustering_Total_Time_sec = Float64[],
	Adaptive_Clustering_AE_Time_sec = Float64[],
	Adaptive_Clustering_Cluster_Time_sec = Float64[],
	Update_Planning_Time_sec = Float64[],
	Solve_Planning_Time_sec = Float64[],
	Solve_First_Integer_Planning_Time_sec = Float64[],
	Solve_Interior_Time_sec = Float64[],
	MP_Is_MILP = Int[],
	VI_Deleted = Int[],
	Adaptive_Clustering_Groups = Int[],
	SP_Solved_Count = Int[])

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

	final_group_map = nothing
	force_certify = false

	historical_subop_runtime = Dict{Int, Dict{Int, NamedTuple}}()

	linking_vars_ref = Dict{Int, Vector{Tuple{VariableRef,String}}}()

	for (w, names) in linking_variables_sub
		linking_vars_ref[w] = [(variable_by_name(planning_problem, name), name) for name in names]
	end

	# Read adaptive grouping settings
	adaptive_grouping_settings_file = joinpath(case_path, "settings", "benders_adaptive_group_settings.json")
	adaptive_grouping_setup = to_string_keys(JSON3.read(read(adaptive_grouping_settings_file, String)))

	#To use subproblem dispatch results for clustering or not
	group_cfg = adaptive_grouping_setup["GroupCutFeatures"]
	include_dispatch = get(group_cfg, "IncludeDispatch", 0) == 1
	dispatch_features = adaptive_grouping_setup["DispatchFeatures"]

	cluster_mode = get(adaptive_grouping_setup, "ClusterMode", "equal")
	cluster_every = get(adaptive_grouping_setup, "ClusterInterval", 1)
	full_SP_solve_iterations = get(adaptive_grouping_setup, "FullSubproblemSolveIterations", 5)
	full_solve_every = get(adaptive_grouping_setup, "FullSolveEvery", 0)

	group_count_cfg = haskey(adaptive_grouping_setup, "GroupCount") ?
		Dict{String,Any}(adaptive_grouping_setup["GroupCount"]) :
		Dict{String,Any}("Mode" => "fixed")

	cluster_event_idx = -1

	adaptive_group_map = nothing
	raw_group_map_prev = nothing
	M_map_prev         = nothing
	subop_sol = Dict{Int,NamedTuple}()   # cache container (type can be Dict() if you prefer)

	# Create log of group medoid at each iteration
	if v
		Kmax = setup[:BendersNumGroups]
		medoid_log = DataFrame(k = Int[])
		for g in 1:Kmax
			medoid_log[!, Symbol("g_$g")] = Int[]
		end
	end

    #### Run Benders iterations
    for k = 0:MaxIter
		#For Benders log
		cpu_adaptive_clustering = 0.0
		autoencoder_training_time = 0.0
		clustering_time = 0.0
		cpu_first_integer_planning_sol = 0.0
		cpu_stab_method = 0.0
		mp_is_milp = (integer_investment == 1 && integer_routine_flag == false) ? 1 : 0
		vi_deleted = 0
		K_eff = 0

		############################ Part 1: Partial SP solving activation ############################
		solve_partial_SP = false

		force_full_by_interval = (full_solve_every > 1) && (k > 0) && (k % full_solve_every == 0)
		clustering_iter   = should_cluster_this_iter(k, cluster_mode, cluster_every)
		have_prev_groups  = (raw_group_map_prev !== nothing)
		past_warm_start   = (k >= full_SP_solve_iterations)

		eligible_between  = (k > 0) && have_prev_groups && !clustering_iter && past_warm_start && !force_full_by_interval
		solve_partial_SP = eligible_between && !force_certify && (mp_is_milp == 0)

		############################ Part 2: Solve SP ############################
		planning_sol_hist = hcat(planning_sol_hist, [planning_sol.values[s] for s in planning_variables])
		start_subop_sol = time();

		if solve_partial_SP
			@info("Solving partial set of subproblems for this iteration")
			solve_ws = unique!(sort!([M_map_prev[s][g] for s in keys(raw_group_map_prev) for g in keys(raw_group_map_prev[s])]))

			if include_dispatch == 1
				subop_sol_new = solve_subproblems_subset(subproblems, planning_sol, expect_feasible_subproblems, solve_ws;include_dispatch = include_dispatch,dispatch_features = dispatch_features,get_flow_func = get_flow_func)
			else
				subop_sol_new = solve_subproblems_subset(subproblems, planning_sol, expect_feasible_subproblems, solve_ws)
			end

			# overwrite only solved SPs, keep cached ones
			for (w, sol) in subop_sol_new
				subop_sol[w] = sol
			end
			@info("Solved $(length(subop_sol_new)) subproblems")
		else
			if include_dispatch == 1
				#Run subproblems with dispatch results stored in solution for adaptive group clustering
				subop_sol = solve_subproblems(subproblems,planning_sol,expect_feasible_subproblems; include_dispatch = include_dispatch, dispatch_features = dispatch_features, get_flow_func = get_flow_func);
			else
				subop_sol = solve_subproblems(subproblems,planning_sol,expect_feasible_subproblems);
			end
			force_certify = false
		end

		cpu_subop_sol = time()-start_subop_sol;
		@info("Solving the subproblems required $(tidy_timing(cpu_subop_sol)) seconds")

		############################ Part 2.1: Logging subproblem stats ############################
		# For Benders Log
		subop_sol_iter = solve_partial_SP ? subop_sol_new : subop_sol
		sp_solved_count = length(keys(subop_sol_iter))

		if v
			write_sp_debug_iteration!(case_path, k, subop_sol_iter; prefix="SP_Debug", v=v)
		end
		
		historical_subop_runtime[k] = Dict{Int, NamedTuple}()
		for w in keys(subop_sol_iter)
			historical_subop_runtime[k][w] = (runtime = subop_sol_iter[w].cpu_subop_run,)
		end

		############################ Part 2.2: Clustering ############################

		iter_path = nothing

		if v
			# Create folder for subproblem results debugging
			output_path = joinpath(case_path, "system", adaptive_grouping_setup["OutputFolder"])
			iter_path = joinpath(output_path, "Iteration_$k")
			isdir(iter_path) || mkpath(iter_path)
		end
	
		BendersNumGroups = setup[:BendersNumGroups]        # this is K_max
		W_total          = length(subop_sol)               # total subproblems
	
		# --- NEW: by default, assume map not updated ---
		group_map_updated = false
	
		# --- Only (re)cluster when schedule says so ---
		if should_cluster_this_iter(k, cluster_mode, cluster_every)
			start_adaptive_clustering = time()
			cluster_event_idx += 1

			mode = get(group_count_cfg, "Mode", "fixed")

			if mode == "fixed"
				K_eff = min(BendersNumGroups, W_total)		
			else
				K_eff = compute_effective_groups(cluster_event_idx, BendersNumGroups, W_total, group_count_cfg)
			end
	
			if K_eff == 1
				adaptive_group_map = Dict{Int, Dict{Int, Vector{Int}}}()
	
				for (s, ws) in period_to_subproblem_map
					groups_s = Dict{Int, Vector{Int}}()
					groups_s[1] = copy(ws)          # all subproblems in period s
					for g in 2:BendersNumGroups
						groups_s[g] = Int[]         # inactive groups
					end
					adaptive_group_map[s] = groups_s
				end
	
			elseif K_eff >= W_total
				adaptive_group_map = Dict{Int, Dict{Int, Vector{Int}}}()
	
				for (s, ws) in period_to_subproblem_map
					groups_s = Dict{Int, Vector{Int}}()
	
					g_idx = 1
					for w in ws
						groups_s[g_idx] = [w]
						g_idx += 1
					end
	
					for g in g_idx:BendersNumGroups
						groups_s[g] = Int[]
					end
	
					adaptive_group_map[s] = groups_s
				end
	
			else
				(M_map, raw_group_map, autoencoder_training_time, clustering_time) =
					run_clustering_benders_subproblems(
						Int(K_eff), subop_sol, subproblems,
						period_to_subproblem_map, adaptive_grouping_setup,
						reshape_wide_func, iter_path; v = v
					)

				if v
					println("M (medoids)")
					for s in sort(collect(keys(M_map)))
						println("Period $s M = ", M_map[s])
					end
				end


				raw_group_map_prev = raw_group_map
				M_map_prev         = M_map
				
				if v
					# choose which period to log (example: first period key that exists)
					s_log = first(sort(collect(keys(M_map))))
					Mvec = M_map[s_log]   # vector of medoids, length K_eff (or Kmax)

					row = Dict{Symbol,Any}(:k => k)

					# fill groups 1..Kmax, put -1 if inactive/missing
					for g in 1:Kmax
						row[Symbol("g_$g")] = (g <= length(Mvec)) ? Mvec[g] : -1
					end

					push!(medoid_log, row)
				end
									
				adaptive_group_map = Dict{Int, Dict{Int, Vector{Int}}}()
	
				for (s, ws) in period_to_subproblem_map
					groups_s_raw = haskey(raw_group_map, s) ?
						raw_group_map[s] : Dict{Int, Vector{Int}}()
	
					groups_s = Dict{Int, Vector{Int}}()
					for g in 1:K_eff
						groups_s[g] = get(groups_s_raw, g, Int[])
					end
					for g in (K_eff+1):BendersNumGroups
						groups_s[g] = Int[]
					end
	
					adaptive_group_map[s] = groups_s
				end
			end
	
			cpu_adaptive_clustering = time() - start_adaptive_clustering
			group_map_updated = true   # we changed the map
			@info("Clustering / group-map construction required $(tidy_timing(cpu_adaptive_clustering)) seconds")
		else
			@info("  Skipping clustering (mode=$cluster_mode, every=$cluster_every), reusing adaptive_group_map")
		end	

		############################ Part 3: Compute UB ############################
		if solve_partial_SP
			UBnew = UB
		else
			UBnew = compute_upper_bound_multi_cuts(planning_problem, planning_sol, subop_sol)
		end

		@info solve_partial_SP ? "Skipping UB certification (partial iter); UB = $UB" : "Computed certified UB: $UBnew"

		if !solve_partial_SP && UBnew < UB
			planning_sol_best = deepcopy(planning_sol);
			subop_sol_best = deepcopy(subop_sol);
			UB = UBnew;
		end

		############################ Part 4: Update Planning Problem ############################
		@info("Updating the planning problem....")
		time_start_update = time()

		if solve_partial_SP
			if v
				ws = sort!(collect(keys(subop_sol_new)))
				@info("[Cuts] k=$k partial: adding multi-cuts for w ∈ $ws")
				@info("[Cuts] k=$k partial: |W|=$(length(ws))")
			end

			update_planning_problem_multi_cuts!(planning_problem,subop_sol_new,planning_sol,linking_variables_sub)
		else
			if v
				ws = sort!(collect(keys(subop_sol)))
				@info("[Cuts] k=$k full: adding multi-cuts for |W|=$(length(ws)); first keys = $(ws[1:min(end,20)])")
				@info("[Cuts] k=$k full: |W|=$(length(ws))")
			end

			update_planning_problem_multi_cuts!(planning_problem,subop_sol,planning_sol,linking_variables_sub)
		end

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

		if any(subop_sol_iter[w].theta_coeff == 0 for w in keys(subop_sol_iter))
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
			:Adaptive_Clustering_Total_Time_sec => cpu_adaptive_clustering,
			:Adaptive_Clustering_AE_Time_sec => autoencoder_training_time,
			:Adaptive_Clustering_Cluster_Time_sec => clustering_time,
			:Update_Planning_Time_sec => time_planning_update,
			:Solve_Planning_Time_sec => cpu_planning_sol,
			:Solve_First_Integer_Planning_Time_sec => cpu_first_integer_planning_sol,
			:Solve_Interior_Time_sec => cpu_stab_method,
			:MP_Is_MILP => mp_is_milp,
			:VI_Deleted => vi_deleted,
			:Adaptive_Clustering_Groups => K_eff,
			:SP_Solved_Count => sp_solved_count
		)

		############################ Part 7: Convergence Check and Interior Problem ############################
        if running_gap <= ConvTol
			if solve_partial_SP
				force_certify = true
				commit_row!(row)
				continue
			else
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

	#Write partial subproblem medoid log
	if v
		CSV.write(joinpath(case_path, "system", "medoid_log.csv"), medoid_log)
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
