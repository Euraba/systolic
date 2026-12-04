(* Systolic scratchpads as one automaton plus a few-line rule per task. Run from the repo root: ocaml docs/rules.ml *)

(* The automaton: a row is built left to right from the row above; each cell sees only the cell to its
   left and the three above it (z outside the grid). A scratchpad is this sweep iterated, one row per step. *)
let sweep f z up =
  let n = Array.length up in
  let g i = if i < 0 || i >= n then z else up.(i) in
  let row = Array.make n z in
  for i = 0 to n - 1 do row.(i) <- f (if i = 0 then z else row.(i - 1)) (g (i - 1)) (g i) (g (i + 1)) done;
  row

(* Multiplication, carry-save: t_i = s_i + c_i + lo(a_i b) + hi(a_{i-1} b); s'_i = t_{i+1} mod 10, c'_i = t_i / 10 *)
type m = { a : int; s : int; c : int }
let t b u l = u.s + u.c + u.a * b mod 10 + l.a * b / 10
let mul_rule b _ ul u ur = { a = u.a; s = t b ur u mod 10; c = t b u ul / 10 }
let carry_rule l _ u _ = let v = u.s + u.c + l.c in { a = 0; s = v mod 10; c = v / 10 }

(* LCS: dh, dv in {0,1}; x = dv on the left, y = dh above *)
type l = { ch : int; h : int; v : int }
let lcs_rule ai l _ u _ = let z = max (max l.v u.h) (Bool.to_int (ai = u.ch)) in { ch = u.ch; h = z - l.v; v = z - u.h }

(* Odd-even transposition sort: a cell's side (0 left of a pair, 1 right, 2 unpaired) follows from its left neighbour *)
type s = { x : int; side : int }
let sort_rule l ul u ur =
  let side = if l.side = 0 then 1 else if (l.side < 0 && u.side = 0) || ur.side < 0 then 2 else 0 in
  { x = (match side with 0 -> min u.x ur.x | 1 -> max ul.x u.x | _ -> u.x); side }

(* Binary to decimal, Horner d <- 2d + bit: the bit enters as the carry at the left edge *)
let b2d_rule l _ u _ = let v = 2 * u.s + l.c in { a = 0; s = v mod 10; c = v / 10 }

(* Drivers and checks against direct computation; digit lists are least significant first *)
let rec digits base x = if x < base then [ x ] else (x mod base) :: digits base (x / base)
let value base l = List.fold_right (fun d acc -> d + (base * acc)) l 0
let z = { a = 0; s = 0; c = 0 }
let mul x y =
  let r = Array.of_list (List.map (fun a -> { z with a }) (digits 10 x @ [ 0 ])) in
  let ps, r = List.fold_left (fun (ps, r) b -> (t b r.(0) z mod 10 :: ps, sweep (mul_rule b) z r)) ([], r) (digits 10 y) in
  value 10 (List.rev ps @ Array.to_list (Array.map (fun m -> m.s) (sweep carry_rule z r)))
let lcs a b =
  let z = { ch = -1; h = 0; v = 0 } in
  let r = List.fold_left (fun r ai -> sweep (lcs_rule ai) z r) (Array.of_list (List.map (fun ch -> { z with ch }) b)) a in
  Array.fold_left (fun n c -> n + c.h) 0 r
let sort xs =
  let n = List.length xs in
  let r = Array.of_list (List.mapi (fun i x -> { x; side = (if i mod 2 = 1 then 1 else if i + 1 < n then 0 else 2) }) xs) in
  Array.to_list (Array.map (fun c -> c.x) (Seq.fold_left (fun r _ -> sweep sort_rule { x = 0; side = -1 } r) r (Seq.init n Fun.id)))
let b2d bits =
  let r = Array.make (List.length bits) z in
  value 10 (Array.to_list (Array.map (fun m -> m.s) (List.fold_left (fun r bit -> sweep b2d_rule { z with c = bit } r) r bits)))

let lcs_dp a b =
  let a, b = Array.of_list a, Array.of_list b in
  let d = Array.make_matrix (Array.length a + 1) (Array.length b + 1) 0 in
  Array.iteri (fun i ai -> Array.iteri (fun j bj -> d.(i + 1).(j + 1) <- if ai = bj then d.(i).(j) + 1 else max d.(i).(j + 1) d.(i + 1).(j)) b) a;
  d.(Array.length a).(Array.length b)

let () =
  Random.init 0;
  for _ = 1 to 20000 do
    let x, y = Random.int 1_000_000_000, Random.int 1_000_000_000 in
    assert (mul x y = x * y);
    let a, b = List.init (1 + Random.int 20) (fun _ -> Random.int 2), List.init (1 + Random.int 20) (fun _ -> Random.int 2) in
    assert (lcs a b = lcs_dp a b);
    let xs = List.init (1 + Random.int 20) (fun _ -> Random.int 10) in
    assert (sort xs = List.sort compare xs);
    let x = Random.int 1_000_000_000 in
    assert (b2d (List.rev (digits 2 x)) = x)
  done;
  print_endline "multiplication, LCS, sorting, binary to decimal: 20000 random instances each, all exact"
